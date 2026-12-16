<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="SafeBarrier-AV v1.0.0: Proof-Carrying Anytime-Valid Hybrid Control Barrier Shield" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/safebarrier-av/releases/tag/v1.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/safebarrier-av?style=flat-square&color=1a73e8&label=Release" alt="Release v1.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25273171"><img src="https://img.shields.io/badge/v1.0.0_DOI-10.5281%2Fzenodo.25273171-1a73e8?style=flat-square" alt="v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/safebarrier-av/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/safebarrier-av/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agent_Index-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar III · Formal Verification & Silicon](https://jordanendres.com/systems) · Related: [`kernelguard-frontier`](https://github.com/inSeas0n/kernelguard-frontier) · [`bpfcert-frontier`](https://github.com/inSeas0n/bpfcert-frontier) · [`dred-egglog`](https://github.com/inSeas0n/dred-egglog) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# SafeBarrier-AV (`v1.0.0`): Proof-Carrying Anytime-Valid Hybrid Control Barrier Shield

**Pure-`Init` Lean 4.37.0 Meta-Theory + Zero-Trust Clarabel SDP -> Exact-Rational `LDL^T` -> Lean 4.37.0 Emitter + Z3 Parametric Oracle + Header-Only `C++20 AVX-512` Fused Runtime Shield (Strictly `0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)) · **Preprint (CC-BY-4.0):** [PDF (`safebarrier-av-v1.0.0.pdf`)](https://github.com/inSeas0n/safebarrier-av/releases/download/v1.0.0/safebarrier-av-v1.0.0.pdf) · [LaTeX Source (`paper/main.tex`)](paper/main.tex)

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Why SafeBarrier-AV?

Safety-critical autonomy and cyber-physical controllers hit four failure modes simultaneously: (1) sequential p-value / CUSUM monitors breach nominal Type-I error under optional stopping while impatient boundary shaping hides inflated false-alarm rates, (2) naive floating-point SOS-CBF SDP solvers admit `-1e-6` near-PSD forgeries and ignore Index-1 DAE algebraic-manifold tangency, (3) Full-Matrix MCBF SDPs burn `> 250 us` per control step, and (4) uncertified IEEE-754 evidence accumulation drifts upward across rounding modes.

**SafeBarrier-AV** fuses formal offline certificates with a sub-microsecond anytime-valid runtime shield strictly on CPU (`0 B` GPU):
1. **Pure-`Init` Lean 4.37.0 Meta-Theory + Zero-Trust Certificate Emitter (`lean/` + `src/safebarrier/sos_mcbf_synth.py`, `lean_emitter.py`):** `26/26` audited `T1`–`T4` theorems (`4` literally empty-axiom, `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`), `8/8` failing negative controls (`rc = 1`), and `4/4` emitted standalone Lean 4.37.0 certificates from Clarabel conic SDP -> exact arbitrary-precision `Fraction` `LDL^T` (`0` polynomial residual, `0.54–0.61 s` compile each).
2. **Header-Only `C++20 AVX-512` / `AVX2` / Scalar Runtime Shield (`include/safebarrier/`):** Outward-safe IEEE-754 dual e-process (`F_t`-predictable DAB + Zero-Bonferroni monotone margin grid) fused with a closed-form Spectral-MCBF 3x3 Jacobi QP (`0.525 us` `p95` at `64x8`, `819.0x` faster than the `0.43 ms` `arXiv:2610.27726` baseline; `0` ULP cross-ISA parity drift).
3. **Fail-Closed Drop-In Python Shield & CLI (`src/safebarrier/shim.py`, `cli.py`):** Enforces `Wall H3` (horizon honesty, `B >= 0`, monotone margin grids, exceedance transfer budgets, and exact-rational Gram PSD refutation).

---

## 1-Line Drop-In Quickstart (CLI & Python Control Gate)

```bash
# Install (CPU-only, zero GPU)
uv sync --extra dev

# Verify all 4 emitted standalone Pure-Init Lean 4.37.0 certificates
uv run --no-sync safebarrier verify-certs

# Run all 10 adversarial soundness red-team attacks
uv run --no-sync safebarrier redteam

# Benchmark native C++20 fused shield latency (64x8 grid) & print sealed Phase-1 summary
uv run --no-sync safebarrier bench-latency --m 64 --gains 8
uv run --no-sync safebarrier audit-summary
```

```python
from safebarrier import SafeBarrierShield, certify_gram_to_lean, guard_control_step

# 1. Fail-closed runtime Dual E-Process + Spectral-MCBF control shield (< 1 us/step):
with SafeBarrierShield(c_max=0.055, dab_a=1.01, b0=0.2, require_level_alpha=True) as shield:
    decision = guard_control_step(
        shield, b_next=0.21, y_loss=0.0, state_x4=[0.0, 0.5, 0.0, 0.5], u_nom2=[2.5, 2.0]
    )

# 2. Zero-trust SOS Gram matrix -> exact-rational LDL^T -> Pure-Init Lean 4.37.0 cert:
receipt = certify_gram_to_lean("my_sos_cbf", [[4.0, 1.0], [1.0, 3.0]], "certs/my_sos_cbf.lean")
```

---

## Sealed Phase-0 & Phase-1 Verification Results (`0 B` GPU)

Pinned by canonical manifest SHA-256 `90e8f8a6bd1bc0e9a12d5d715936ae1c3095992c00207ef19f05c76212b745e8` (`n_boot = 5,000` paired cluster bootstrap) in `bench/manifests/phase1_manifest.json`, `bench/results/phase1_benchmark_report.json`, and `bench/results/phase1_summary.md`:

| Verification Axis | Measured Outcome |
| :--- | :--- |
| **Phase-0 Lean 4.37.0 Tower (`T1`–`T4`)** | **`26 / 26`** Pure-`Init` theorems (`4` empty-axiom, `22` `<= {propext, Classical.choice, Quot.sound}`, `0` Mathlib, `0` `sorryAx`) + **`8 / 8`** failing negative controls (`rc = 1`) |
| **Clarabel -> `LDL^T` -> Lean 4.37.0 Certs** | **`4 / 4` PASS** (`dae_power_sos_cbf`, `quartic_sos_6x6`, `spectral_mcbf_3x3`, `patient_horizon_guard`) · `0` exact poly residual · `0.54–0.61 s` compile |
| **Bench 1: Unicycle Shift Corridor (`120` eps)** | Valid-null Type-I (`alpha = 5%`): SafeBarrier DAB **`0.00%`** vs CUSUM **`29.33%`** (optional-stopping breach) · Post-shift detection **`99.2%`** (`[97.5, 100.0]%`) vs direct `2.5%` / split conformal `0.0%` |
| **Bench 2: Pentagon & Spectrahedron MCBF** | C++ Spectral-MCBF **`98.62%`** feasible, **`100.0%`** safe invariant, **`6.7 us`** mean solve -> **`46.8x` speedup** over Clarabel Full-Matrix Eq. (30) (`250.1 us`) |
| **Bench 3: Index-1 Power DAE SOS-CBF** | `dae_projected`: **`100.0%`** barrier safe, **`0.0000`** tangency residual, `max |u| = 0.057` vs `naive_ode`: `4.0%` safe, `5.1030` tangency residual, `max |u| = 4.673` |
| **Bench 4: VLA (`180` eps) + AVX-512 Sweep** | `safebarrier_dual_repaired`: **`0.0%` unsafe exit**, **`81.7%` task completed** (vs `no_stop` `66.7%` unsafe / `33.3%` completed) · Headline `64x8` AVX-512 **`p95 = 0.525 us`** (**`819.0x` faster** than `0.43 ms` baseline) |
| **Adversarial Red-Team Suite (`ATK-01`..`10`)** | **`10 / 10` PASS** (`100.0%` caught across Python, Exact `Fraction`, C++20, and Lean 4.37.0) |

---

## Reproducing All Checks Locally (`0 B` GPU)

```bash
# 1. Lean 4.37.0 Pure-Init T1-T4 tower & axiom audit
lake -d lean build
lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean

# 2. Python + Z3 + Clarabel + C++20 native bridge (auto-compiles MSVC DLL on Windows or g++ .so on Linux)
uv sync --extra dev
uv run --no-sync ruff check src tests bench
uv run --no-sync ty check src tests bench
uv run --no-sync python -m pytest -v

# 3. CLI certificate, red-team, latency & sealed manifest checks
uv run --no-sync safebarrier verify-certs
uv run --no-sync safebarrier redteam
uv run --no-sync safebarrier audit-summary
```

---

## Licensing & Acknowledgments

- **Code (`include/`, `src/`, `bench/*.py`, `tests/`):** `MIT` (verbatim SPDX in [LICENSE](LICENSE)).
- **Formal Proofs, Emitted Certificates & Sealed Audit Data (`lean/`, `bench/manifests/`, `bench/results/`):** `CC0-1.0` (verbatim SPDX in [LICENSE-DATA-CC0](LICENSE-DATA-CC0)).
- **Technical Monograph & Figures (`paper/`):** `CC-BY-4.0` (verbatim SPDX in [LICENSE-DOCS-CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0)).
- **AI Assistance Disclosure:** Developed with AI assistance from **Gemini 4 Neon xHigh**; all mathematical theorems, Z3 parametric proofs, exact-rational `LDL^T` factorizations, emitted Pure-`Init` Lean 4.37.0 certificates, and C++20/Python verification suites were machine-checked independently on CPU.
