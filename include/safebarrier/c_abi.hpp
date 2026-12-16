// SPDX-License-Identifier: MIT
// SafeBarrier-AV Stable C ABI for Python ctypes parity & < 50 us AVX-512 latency sweeps.

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#if defined(SAFEBARRIER_BUILD_DLL)
#define SB_API __declspec(dllexport)
#else
#define SB_API __declspec(dllimport)
#endif
#else
#define SB_API __attribute__((visibility("default")))
#endif

extern "C" {

typedef struct sb_shield_handle sb_shield_handle;

typedef struct sb_step_result {
    int32_t step;
    int32_t dab_alarm;
    int32_t certified_count;
    int32_t deployed_margin_idx;
    int32_t fallback_triggered;
    int32_t isa_used;
    double dab_lam_used;
    double dab_evidence;
    double dab_threshold;
    double deployed_margin;
    double min_mixture;
    double max_mixture;
} sb_step_result;

typedef struct sb_mcbf_info {
    int32_t feasible;
    int32_t pent_active_idx;
    double lam_pent;
    double lam_spec;
    double eig_residual;
    double c_margin_used;
} sb_mcbf_info;

typedef struct sb_horizon_info {
    int32_t level_alpha_certified;
    double episode_bound;
    double step_bound;
    double threshold_at_step;
} sb_horizon_info;

typedef struct sb_bench_stats {
    int32_t isa_used;
    int32_t m;
    int32_t l;
    int32_t iters;
    double min_us;
    double p50_us;
    double p95_us;
    double p99_us;
    double max_us;
    double mean_us;
    double sink_checksum;
} sb_bench_stats;

SB_API int32_t sb_detect_isa(void);

SB_API int32_t sb_theorem4_bound(
    double alpha,
    double a,
    int32_t k_max,
    int32_t step,
    int32_t require_level_alpha,
    sb_horizon_info* out_info);

SB_API sb_shield_handle* sb_shield_create(
    const double* margins,
    int32_t m,
    const double* gains,
    int32_t l,
    double c_max,
    double alpha_grid,
    double alpha_0,
    double delta_grid,
    double dab_alpha,
    double dab_a,
    int32_t dab_k_max,
    double dab_gamma,
    double dab_u_cap,
    int32_t require_level_alpha,
    int32_t direct_mode,
    int32_t revoke_on_alarm,
    int32_t* out_err);

SB_API void sb_shield_destroy(sb_shield_handle* handle);

SB_API int32_t sb_shield_reset(sb_shield_handle* handle, double b0);

SB_API int32_t sb_eprocess_step(
    sb_shield_handle* handle,
    int32_t isa_mode,
    double b_next,
    double y_loss,
    double transfer_risk,
    sb_step_result* out_res);

SB_API int32_t sb_eprocess_get_mixtures(
    const sb_shield_handle* handle,
    double* out_mixtures,
    int32_t max_m);

SB_API int32_t sb_eprocess_get_certified(
    const sb_shield_handle* handle,
    uint8_t* out_cert,
    int32_t max_m);

SB_API int32_t sb_spectral_mcbf_step(
    const double* x4,
    const double* u_nom2,
    double gamma_cbf,
    double c_margin,
    double u_bound,
    double* out_u2,
    sb_mcbf_info* out_info);

SB_API int32_t sb_fused_shield_step(
    sb_shield_handle* handle,
    int32_t isa_mode,
    double b_next,
    double y_loss,
    double transfer_risk,
    const double* x4,
    const double* u_nom2,
    double gamma_cbf,
    double u_bound,
    double* out_u2,
    sb_step_result* out_step,
    sb_mcbf_info* out_mcbf);

SB_API int32_t sb_dae_power_cbf_step(
    const double* x4,
    double u_nom,
    double alpha_cbf,
    int32_t projected_mode,
    double u_bound,
    double* out_u,
    double* out_tangent_res);

SB_API int32_t sb_benchmark_fused_step(
    int32_t m,
    int32_t l,
    int32_t isa_mode,
    int32_t warmup_iters,
    int32_t measure_iters,
    sb_bench_stats* out_stats);

}  // extern "C"
