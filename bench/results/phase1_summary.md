# SafeBarrier-AV Phase-1 Sealed Benchmark & Verification Report

- **Manifest SHA-256:** `90e8f8a6bd1bc0e9a12d5d715936ae1c3095992c00207ef19f05c76212b745e8`
- **GPU Policy:** `0 B GPU` (`CUDA_VISIBLE_DEVICES=-1`)
- **Bootstrap:** `n_boot = 5000` paired cluster bootstrap 95% CIs
- **Red-Team Suite:** `10 / 10` PASS
- **Emitted Pure-Init Lean 4.37.0 Certs:** `4 / 4` PASS (< 2 s each)

## Emitted Clarabel -> Exact-Rational LDL^T -> Lean 4.37.0 Certificates

| Certificate | Clarabel | Exact Min Pivot | Poly Res | Lean Pass | Compile (s) | Axioms |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `dae_power_sos_cbf` | `Solved` | `0.049` | `0` | `True` | `0.597` | `propext, Classical.choice, Quot.sound` |
| `quartic_sos_6x6` | `Solved` | `1` | `0` | `True` | `0.614` | `propext, Classical.choice, Quot.sound` |
| `spectral_mcbf_3x3` | `Solved` | `1.057` | `0` | `True` | `0.560` | `propext, Classical.choice, Quot.sound` |
| `patient_horizon_guard` | `n/a` | `0` | `0` | `True` | `0.540` | `propext` |

## Benchmark 1: Non-i.i.d. Unicycle Corridor Under Sudden Shift

### Valid-Null Type-I Calibration (alpha = 5%)
- `SafeBarrier DAB (a = 1, certified level-alpha)`: 0.00% [0.00, 0.00]%
- `SafeBarrier DAB Patient (K ln a = 4, certified level-alpha)`: 0.00% [0.00, 0.00]%
- `SafeBarrier DAB Impatient (K ln a = -1, honest Thm4 bound=13.52%, level_alpha_certified=False)`: 0.00% [0.00, 0.00]%
- `Direct Monitor (lambda = 1/B)`: 0.33% [0.00, 1.00]%
- `CUSUM / Sequential p-value (optional-stopping breach!)`: 29.33% [22.33, 36.67]%

### Sudden Distribution-Shift Corridor (120 episodes, 20 clusters)

| Method | Safety Viol (%) | CBF Viol (%) | Conservatism (c/c_max) | Post-Shift Det (%) | Det Delay (steps) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `safebarrier_av` | 50.00% [30.00, 70.00]% | 4.75% [2.55, 7.05]% | 0.679 [0.654, 0.702] | 99.2% [97.5, 100.0]% | 40.0 [34.8, 45.8] |
| `static_cmax` | 0.00% [0.00, 0.00]% | 0.00% [0.00, 0.00]% | 1.000 [1.000, 1.000] | 0.0% [0.0, 0.0]% | 120.0 [120.0, 120.0] |
| `direct_monitor` | 76.67% [61.67, 90.00]% | 12.60% [8.94, 16.30]% | 0.325 [0.322, 0.328] | 2.5% [0.0, 6.7]% | 119.8 [119.5, 120.0] |
| `cusum_pvalue` | 45.00% [25.00, 65.00]% | 4.43% [2.36, 6.59]% | 0.708 [0.689, 0.724] | 100.0% [100.0, 100.0]% | 33.4 [29.9, 37.6] |
| `split_conformal` | 80.00% [65.00, 92.50]% | 12.30% [8.80, 16.00]% | 0.081 [0.081, 0.081] | 0.0% [0.0, 0.0]% | 120.0 [120.0, 120.0] |

## Benchmark 2: Double-Integrator Nonconvex Pentagon & Spectrahedron MCBF

- Canonical 1200-step C++ Spectral-MCBF vs Clarabel Full-Matrix Eq.(30) speedup: **`46.8x`**

| Filter | Feasibility (%) | Safe Invariant (%) | Mean Solve (us) | Final Goal Dist |
| :--- | :---: | :---: | :---: | :---: |
| `spectral_mcbf_cpp` | 98.62% [98.48, 98.75]% | 100.0% [100.0, 100.0]% | 6.7 [6.1, 7.5] | 5.958 [5.238, 6.776] |
| `full_matrix_eq24` | 97.07% [94.67, 98.73]% | 100.0% [100.0, 100.0]% | 244.0 [229.9, 258.9] | 7.430 [6.889, 7.971] |
| `full_matrix_eq30` | 97.80% [97.33, 98.23]% | 100.0% [100.0, 100.0]% | 250.1 [236.6, 263.0] | 6.107 [5.430, 6.893] |

## Benchmark 3: Index-1 Power System DAE SOS-CBF vs Naive ODE-CBF

- Canonical 8s (4000-step) DAE-Projected min barrier: `0.0010` (max|u|=`0.0637`) vs Naive ODE min barrier: `-0.1956` (max|u|=`3.6747`) vs Droop-only: `-2.3606`

| Filter | Barrier Safe (%) | Voltage Safe (%) | Min Barrier | Max |u| | Filter Tangency Res |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dae_projected` | 100.0% [100.0, 100.0]% | 100.0% [100.0, 100.0]% | 0.0712 [0.0603, 0.0813] | 0.057 [0.053, 0.061] | 0.0000 [0.0000, 0.0000] |
| `naive_ode` | 4.0% [0.0, 12.0]% | 100.0% [100.0, 100.0]% | -0.2164 [-0.3076, -0.1384] | 4.673 [3.299, 6.113] | 5.1030 [4.8828, 5.3040] |
| `droop_only` | 0.0% [0.0, 0.0]% | 100.0% [100.0, 100.0]% | -0.8562 [-0.9581, -0.7642] | 0.033 [0.032, 0.034] | 0.0000 [0.0000, 0.0000] |

## Benchmark 4: Closed-Loop VLA Intervention & < 50 us AVX-512 Sweep

- Detected CPU ISA: **`avx512`** | Headline `64 x 8` AVX-512 p95 = **`0.525 us`** (`819.0x` faster than 0.43 ms baseline; `< 50 us` = `True`)

### VLA Faulty Rollouts (180 episodes, 30 task-init clusters)

| Policy Mode | Alarm (%) | Unsafe Exit (%) | Task Completed (%) |
| :--- | :---: | :---: | :---: |
| `no_stop` | 60.0% [50.0, 70.0]% | 66.7% [66.7, 66.7]% | 33.3% [33.3, 33.3]% |
| `dab_stop_a1` | 60.0% [50.0, 70.0]% | 12.8% [5.6, 20.6]% | 27.2% [22.2, 31.1]% |
| `dab_stop_impatient` | 90.6% [85.6, 95.0]% | 0.0% [0.0, 0.0]% | 9.4% [5.0, 14.4]% |
| `safebarrier_dual_repaired` | 18.3% [6.7, 31.7]% | 0.0% [0.0, 0.0]% | 81.7% [66.7, 93.3]% |

### Fused Dual E-Process + Spectral-MCBF-QP Throughput Sweep

| Grid (M x L) | Scalar p95 (us) | AVX2 p95 (us) | AVX-512 p95 (us) | Python Ref p95 (us) | AVX-512 vs 0.43 ms |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `16 x 8` | `0.675` | `0.425` | **`0.356`** | `13.6` | **`1207.0x`** |
| `32 x 8` | `0.706` | `0.450` | **`0.406`** | `28.2` | **`1058.5x`** |
| `64 x 8` | `1.038` | `0.506` | **`0.525`** | `51.6` | **`819.0x`** |
| `128 x 8` | `2.544` | `0.669` | **`0.681`** | `122.3` | **`631.2x`** |
| `64 x 16` | `3.750` | `1.487` | **`1.569`** | `192.6` | **`274.1x`** |
