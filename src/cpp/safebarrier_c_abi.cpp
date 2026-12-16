// SPDX-License-Identifier: MIT
// SafeBarrier-AV C++20 DLL Implementation Unit (Zero External Runtime Deps).

#define SAFEBARRIER_BUILD_DLL 1

#include "safebarrier/c_abi.hpp"
#include "safebarrier/eprocess_avx512.hpp"
#include "safebarrier/spectral_mcbf_qp.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <new>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

struct sb_shield_handle {
    safebarrier::DualEProcessShield shield;
    safebarrier::PaperMCBFGeometry geom;
};

namespace {

inline void* alloc_aligned_64(std::size_t nbytes) noexcept {
#if defined(_WIN32)
    return _aligned_malloc(nbytes, 64);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, nbytes) != 0) return nullptr;
    return ptr;
#endif
}

inline void free_aligned_64(void* ptr) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline void fill_step_result(const safebarrier::DualStepOutput& src, sb_step_result& dst) noexcept {
    dst.step = src.step;
    dst.dab_alarm = src.dab_alarm;
    dst.certified_count = src.certified_count;
    dst.deployed_margin_idx = src.deployed_margin_idx;
    dst.fallback_triggered = src.fallback_triggered;
    dst.isa_used = src.isa_used;
    dst.dab_lam_used = src.dab_lam_used;
    dst.dab_evidence = src.dab_evidence;
    dst.dab_threshold = src.dab_threshold;
    dst.deployed_margin = src.deployed_margin;
    dst.min_mixture = src.min_mixture;
    dst.max_mixture = src.max_mixture;
}

inline double now_us_qpc() noexcept {
#if defined(_WIN32)
    static double inv_freq_us = []() noexcept {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return 1e6 / static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return static_cast<double>(t.QuadPart) * inv_freq_us;
#else
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
#endif
}

}  // namespace

extern "C" {

SB_API int32_t sb_detect_isa(void) {
    return safebarrier::detect_cpu_isa();
}

SB_API int32_t sb_theorem4_bound(
    double alpha,
    double a,
    int32_t k_max,
    int32_t step,
    int32_t require_level_alpha,
    sb_horizon_info* out_info) {
    if (!out_info) return safebarrier::SB_ERR_INVALID_ARG;
    safebarrier::HorizonBoundInfo hb{};
    const int rc = safebarrier::compute_theorem4_bound(
        alpha, a, k_max, step, require_level_alpha != 0, hb);
    out_info->level_alpha_certified = hb.level_alpha_certified;
    out_info->episode_bound = hb.episode_bound;
    out_info->step_bound = hb.step_bound;
    out_info->threshold_at_step = hb.threshold_at_step;
    return rc;
}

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
    int32_t* out_err) {
    if (m <= 0 || l <= 0) {
        if (out_err) *out_err = safebarrier::SB_ERR_INVALID_ARG;
        return nullptr;
    }
    void* mem = alloc_aligned_64(sizeof(sb_shield_handle));
    if (!mem) {
        if (out_err) *out_err = safebarrier::SB_ERR_INVALID_ARG;
        return nullptr;
    }
    sb_shield_handle* h = new (mem) sb_shield_handle();
    h->geom = safebarrier::PaperMCBFGeometry::make_default();
    const int rc = h->shield.init(
        margins,
        static_cast<std::size_t>(m),
        gains,
        static_cast<std::size_t>(l),
        c_max,
        alpha_grid,
        alpha_0,
        delta_grid,
        dab_alpha,
        dab_a,
        dab_k_max,
        dab_gamma,
        dab_u_cap,
        require_level_alpha,
        direct_mode,
        revoke_on_alarm);
    if (out_err) *out_err = rc;
    if (rc != safebarrier::SB_OK) {
        h->~sb_shield_handle();
        free_aligned_64(h);
        return nullptr;
    }
    return h;
}

SB_API void sb_shield_destroy(sb_shield_handle* handle) {
    if (!handle) return;
    handle->~sb_shield_handle();
    free_aligned_64(handle);
}

SB_API int32_t sb_shield_reset(sb_shield_handle* handle, double b0) {
    if (!handle) return safebarrier::SB_ERR_INVALID_ARG;
    return handle->shield.reset(b0);
}

SB_API int32_t sb_eprocess_step(
    sb_shield_handle* handle,
    int32_t isa_mode,
    double b_next,
    double y_loss,
    double transfer_risk,
    sb_step_result* out_res) {
    if (!handle || !out_res) return safebarrier::SB_ERR_INVALID_ARG;
    safebarrier::DualStepOutput out{};
    const int rc = handle->shield.step(isa_mode, b_next, y_loss, transfer_risk, out);
    if (rc != safebarrier::SB_OK) return rc;
    fill_step_result(out, *out_res);
    return safebarrier::SB_OK;
}

SB_API int32_t sb_eprocess_get_mixtures(
    const sb_shield_handle* handle,
    double* out_mixtures,
    int32_t max_m) {
    if (!handle || !out_mixtures || max_m < static_cast<int32_t>(handle->shield.m)) {
        return safebarrier::SB_ERR_INVALID_ARG;
    }
    for (std::size_t i = 0; i < handle->shield.m; ++i) {
        out_mixtures[i] = handle->shield.mixtures[i];
    }
    return static_cast<int32_t>(handle->shield.m);
}

SB_API int32_t sb_eprocess_get_certified(
    const sb_shield_handle* handle,
    uint8_t* out_cert,
    int32_t max_m) {
    if (!handle || !out_cert || max_m < static_cast<int32_t>(handle->shield.m)) {
        return safebarrier::SB_ERR_INVALID_ARG;
    }
    for (std::size_t i = 0; i < handle->shield.m; ++i) {
        out_cert[i] = handle->shield.certified[i];
    }
    return static_cast<int32_t>(handle->shield.m);
}

SB_API int32_t sb_spectral_mcbf_step(
    const double* x4,
    const double* u_nom2,
    double gamma_cbf,
    double c_margin,
    double u_bound,
    double* out_u2,
    sb_mcbf_info* out_info) {
    if (!x4 || !u_nom2 || !out_u2 || !out_info) return safebarrier::SB_ERR_INVALID_ARG;
    const auto geom = safebarrier::PaperMCBFGeometry::make_default();
    safebarrier::SpectralMCBFInfo info{};
    const int feas = safebarrier::spectral_mcbf_filter_step(
        geom, x4, u_nom2, gamma_cbf, c_margin, u_bound, out_u2, info);
    out_info->feasible = info.feasible;
    out_info->pent_active_idx = info.pent_active_idx;
    out_info->lam_pent = info.lam_pent;
    out_info->lam_spec = info.lam_spec;
    out_info->eig_residual = info.eig_residual;
    out_info->c_margin_used = info.c_margin_used;
    return feas;
}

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
    sb_mcbf_info* out_mcbf) {
    if (!handle || !x4 || !u_nom2 || !out_u2 || !out_step || !out_mcbf) {
        return safebarrier::SB_ERR_INVALID_ARG;
    }
    safebarrier::DualStepOutput step_out{};
    const int rc = handle->shield.step(isa_mode, b_next, y_loss, transfer_risk, step_out);
    if (rc != safebarrier::SB_OK) return rc;
    fill_step_result(step_out, *out_step);

    safebarrier::SpectralMCBFInfo minfo{};
    safebarrier::spectral_mcbf_filter_step(
        handle->geom,
        x4,
        u_nom2,
        gamma_cbf,
        step_out.deployed_margin,
        u_bound,
        out_u2,
        minfo);
    out_mcbf->feasible = minfo.feasible;
    out_mcbf->pent_active_idx = minfo.pent_active_idx;
    out_mcbf->lam_pent = minfo.lam_pent;
    out_mcbf->lam_spec = minfo.lam_spec;
    out_mcbf->eig_residual = minfo.eig_residual;
    out_mcbf->c_margin_used = minfo.c_margin_used;
    return safebarrier::SB_OK;
}

SB_API int32_t sb_dae_power_cbf_step(
    const double* x4,
    double u_nom,
    double alpha_cbf,
    int32_t projected_mode,
    double u_bound,
    double* out_u,
    double* out_tangent_res) {
    if (!x4 || !out_u) return safebarrier::SB_ERR_INVALID_ARG;
    return safebarrier::dae_power_cbf_filter_step(
        x4, u_nom, alpha_cbf, projected_mode, u_bound, out_u, out_tangent_res);
}

SB_API int32_t sb_benchmark_fused_step(
    int32_t m,
    int32_t l,
    int32_t isa_mode,
    int32_t warmup_iters,
    int32_t measure_iters,
    sb_bench_stats* out_stats) {
    if (!out_stats || m <= 0 || l <= 0 || m > static_cast<int32_t>(safebarrier::SB_MAX_M) ||
        l > static_cast<int32_t>(safebarrier::SB_MAX_L) || measure_iters <= 0) {
        return safebarrier::SB_ERR_INVALID_ARG;
    }

    std::vector<double> margins(static_cast<std::size_t>(m));
    std::vector<double> gains(static_cast<std::size_t>(l));
    for (int32_t i = 0; i < m; ++i) {
        margins[static_cast<std::size_t>(i)] = 0.005 * static_cast<double>(i + 1);
    }
    const double c_max = 0.005 * static_cast<double>(m + 2);
    for (int32_t j = 0; j < l; ++j) {
        gains[static_cast<std::size_t>(j)] = 0.1 + 0.85 * static_cast<double>(j) / static_cast<double>(std::max(1, l - 1));
    }

    int32_t err = 0;
    sb_shield_handle* h = sb_shield_create(
        margins.data(), m, gains.data(), l, c_max,
        0.15, 0.25, 0.05, 0.05, 1.0, 400, 0.92, 100.0, 1, 0, 1, &err);
    if (!h) return err;

    sb_shield_reset(h, 0.25);

    double x4[4] = {1.8, 0.9, 4.9, 0.7};
    double u_nom[2] = {1.2, 0.8};
    double u_out[2] = {0.0, 0.0};
    sb_step_result sres{};
    sb_mcbf_info minfo{};
    double checksum = 0.0;

    // Warmup
    for (int32_t it = 0; it < warmup_iters; ++it) {
        if ((it & 255) == 0) sb_shield_reset(h, 0.25);
        const double b_next = 0.24 + 0.0001 * static_cast<double>(it & 31);
        const double y_loss = 0.012 + 0.0003 * static_cast<double>(it & 15);
        sb_fused_shield_step(h, isa_mode, b_next, y_loss, 0.01, x4, u_nom, 0.2, 15.0, u_out, &sres, &minfo);
        checksum += u_out[0] + u_out[1] + sres.deployed_margin;
    }

    // Measure batched bursts of K=16 steps per QPC sample to exceed 100ns QPC tick resolution cleanly
    constexpr int32_t BATCH = 16;
    std::vector<double> samples_us(static_cast<std::size_t>(measure_iters));
    int32_t isa_used = 0;
    for (int32_t it = 0; it < measure_iters; ++it) {
        if ((it & 63) == 0) sb_shield_reset(h, 0.25);
        const double t0 = now_us_qpc();
        for (int32_t b = 0; b < BATCH; ++b) {
            const int32_t idx = (it * BATCH + b) & 31;
            const double b_next = 0.24 + 0.0001 * static_cast<double>(idx);
            const double y_loss = 0.012 + 0.0003 * static_cast<double>(idx & 15);
            x4[0] = 1.6 + 0.02 * static_cast<double>(idx);
            x4[2] = 4.6 + 0.02 * static_cast<double>(idx);
            sb_fused_shield_step(
                h, isa_mode, b_next, y_loss, 0.01, x4, u_nom, 0.2, 15.0, u_out, &sres, &minfo);
            checksum += u_out[0] + 0.001 * sres.max_mixture;
        }
        const double t1 = now_us_qpc();
        samples_us[static_cast<std::size_t>(it)] = (t1 - t0) / static_cast<double>(BATCH);
        isa_used = sres.isa_used;
    }

    std::sort(samples_us.begin(), samples_us.end());
    double sum = 0.0;
    for (double v : samples_us) sum += v;
    const auto q_idx = [&](double q) -> std::size_t {
        const std::size_t idx = static_cast<std::size_t>(q * static_cast<double>(samples_us.size() - 1));
        return std::min(idx, samples_us.size() - 1);
    };

    out_stats->isa_used = isa_used;
    out_stats->m = m;
    out_stats->l = l;
    out_stats->iters = measure_iters * BATCH;
    out_stats->min_us = samples_us.front();
    out_stats->p50_us = samples_us[q_idx(0.50)];
    out_stats->p95_us = samples_us[q_idx(0.95)];
    out_stats->p99_us = samples_us[q_idx(0.99)];
    out_stats->max_us = samples_us.back();
    out_stats->mean_us = sum / static_cast<double>(samples_us.size());
    out_stats->sink_checksum = checksum;

    sb_shield_destroy(h);
    return safebarrier::SB_OK;
}

}  // extern "C"
