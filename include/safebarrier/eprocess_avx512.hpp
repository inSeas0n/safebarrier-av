// SPDX-License-Identifier: MIT
// SafeBarrier-AV Header-Only Zero-Dep C++20 AVX-512 / AVX2 / Scalar Dual E-Process Shield
// Enforces Wall H3 (F_t predictability, outward-safe rounding, horizon honesty) &
// Wall H4 (zero external deps, /fp:precise zero-FMA exact parity vs Python reference).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace safebarrier {

inline constexpr int SB_ISA_SCALAR = 0;
inline constexpr int SB_ISA_AVX2 = 1;
inline constexpr int SB_ISA_AVX512 = 2;
inline constexpr int SB_ISA_AUTO = 3;

inline constexpr int SB_OK = 0;
inline constexpr int SB_ERR_INVALID_ARG = -1;
inline constexpr int SB_ERR_NONMONOTONE_GRID = -2;
inline constexpr int SB_ERR_OVERBET_GAIN = -3;
inline constexpr int SB_ERR_IMPATIENT_REJECTED = -4;
inline constexpr int SB_ERR_INVALID_BARRIER = -5;
inline constexpr int SB_ERR_INVALID_LOSS = -6;

inline constexpr std::size_t SB_MAX_M = 256;
inline constexpr std::size_t SB_MAX_L = 64;
inline constexpr double SB_DBL_EPSILON = 2.220446049250313e-16;
inline constexpr double SB_EPS_ULP = 4.0 * SB_DBL_EPSILON;
inline constexpr double SB_EVIDENCE_CAP = 1e300;

inline double round_down_ulp(double x, int ulps = 1) noexcept {
    double out = x;
    for (int i = 0; i < ulps; ++i) {
        out = std::nextafter(out, -std::numeric_limits<double>::infinity());
    }
    return out;
}

inline double round_up_ulp(double x, int ulps = 1) noexcept {
    double out = x;
    for (int i = 0; i < ulps; ++i) {
        out = std::nextafter(out, std::numeric_limits<double>::infinity());
    }
    return out;
}

inline int detect_cpu_isa() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 7) {
        return SB_ISA_SCALAR;
    }
    __cpuid(regs, 1);
    const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
    const bool has_avx = (regs[2] & (1 << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return SB_ISA_SCALAR;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    const bool os_avx = ((xcr0 & 0x6ULL) == 0x6ULL);
    const bool os_avx512 = ((xcr0 & 0xE6ULL) == 0xE6ULL);

    __cpuidex(regs, 7, 0);
    const bool has_avx2 = (regs[1] & (1 << 5)) != 0;
    const bool has_avx512f = (regs[1] & (1 << 16)) != 0;
    if (os_avx512 && has_avx512f) {
        return SB_ISA_AVX512;
    }
    if (os_avx && has_avx2) {
        return SB_ISA_AVX2;
    }
    return SB_ISA_SCALAR;
#elif defined(__GNUC__) && defined(__x86_64__)
    if (__builtin_cpu_supports("avx512f")) {
        return SB_ISA_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return SB_ISA_AVX2;
    }
    return SB_ISA_SCALAR;
#else
    return SB_ISA_SCALAR;
#endif
}

struct HorizonBoundInfo {
    int level_alpha_certified;
    double episode_bound;
    double step_bound;
    double threshold_at_step;
};

inline int compute_theorem4_bound(
    double alpha,
    double a,
    int k_max,
    int step,
    bool require_level_alpha,
    HorizonBoundInfo& out) noexcept {
    if (!std::isfinite(alpha) || !(alpha > 0.0 && alpha < 1.0)) {
        return SB_ERR_INVALID_ARG;
    }
    if (!std::isfinite(a) || !(a > 0.0) || k_max < 1 || step < 1 || step > k_max) {
        return SB_ERR_INVALID_ARG;
    }
    const int rem = k_max - step;
    out.threshold_at_step = round_up_ulp(std::pow(a, static_cast<double>(rem)) / alpha, 4);
    if (a >= 1.0) {
        out.level_alpha_certified = 1;
        out.episode_bound = alpha;
        const double sb = alpha * std::pow(a, -static_cast<double>(rem));
        out.step_bound = sb < 1.0 ? sb : 1.0;
        return SB_OK;
    }
    if (require_level_alpha) {
        out.level_alpha_certified = 0;
        const double inf_b = alpha * std::pow(a, -static_cast<double>(k_max - 1));
        out.episode_bound = inf_b < 1.0 ? inf_b : 1.0;
        out.step_bound = out.episode_bound;
        return SB_ERR_IMPATIENT_REJECTED;
    }
    out.level_alpha_certified = 0;
    const double inf_b = alpha * std::pow(a, -static_cast<double>(k_max - 1));
    out.episode_bound = inf_b < 1.0 ? inf_b : 1.0;
    out.step_bound = out.episode_bound;
    return SB_OK;
}

struct DualStepOutput {
    int step;
    int dab_alarm;
    int certified_count;
    int deployed_margin_idx;  // -1 => fallback to c_max
    int fallback_triggered;
    int isa_used;
    double dab_lam_used;
    double dab_evidence;
    double dab_threshold;
    double deployed_margin;
    double min_mixture;
    double max_mixture;
};

struct alignas(64) DualEProcessShield {
    // Margin grid (M x L, row-padded to 8-double 64-byte boundaries)
    std::size_t m = 0;
    std::size_t l = 0;
    std::size_t l_stride = 8;

    double c_max = 1.0;
    double alpha_grid = 0.15;
    double alpha_0 = 0.25;
    double delta_grid = 0.05;
    double threshold_grid = 20.0;
    double inv_l = 0.125;
    double transfer_budget = 0.1;

    alignas(64) double margins[SB_MAX_M]{};
    alignas(64) double gains[SB_MAX_L]{};
    alignas(64) double gain_pass[SB_MAX_L]{};
    alignas(64) double gain_fail[SB_MAX_L]{};
    alignas(64) double e_grid[SB_MAX_M * SB_MAX_L]{};
    alignas(64) double mixtures[SB_MAX_M]{};
    uint8_t certified[SB_MAX_M]{};
    int cert_step[SB_MAX_M]{};

    // DAB + a-horizon monitor state (2610.27726)
    double dab_alpha = 0.05;
    double dab_a = 1.0;
    double dab_gamma = 0.92;
    double dab_u_cap = 100.0;
    double dab_eps = 1e-12;
    int dab_k_max = 400;
    int dab_direct_mode = 0;
    int revoke_on_dab_alarm = 1;

    int step_count = 0;
    double dab_s_mom = 0.0;
    double dab_q_mom = 0.0;
    double dab_evidence = 1.0;
    double dab_b_curr = 0.0;
    int dab_alarmed = 0;
    int dab_alarm_step = 0;
    int revoked_on_alarm = 0;
    int initialized_b0 = 0;

    int init(
        const double* margins_in,
        std::size_t m_in,
        const double* gains_in,
        std::size_t l_in,
        double c_max_in,
        double alpha_grid_in,
        double alpha_0_in,
        double delta_grid_in,
        double dab_alpha_in,
        double dab_a_in,
        int dab_k_max_in,
        double dab_gamma_in,
        double dab_u_cap_in,
        int require_level_alpha,
        int direct_mode,
        int revoke_on_alarm) noexcept {
        if (!margins_in || !gains_in || m_in == 0 || m_in > SB_MAX_M || l_in == 0 || l_in > SB_MAX_L) {
            return SB_ERR_INVALID_ARG;
        }
        if (!std::isfinite(c_max_in) || c_max_in <= 0.0) {
            return SB_ERR_INVALID_ARG;
        }
        if (!std::isfinite(alpha_grid_in) || !std::isfinite(alpha_0_in) ||
            !(alpha_grid_in > 0.0 && alpha_grid_in <= alpha_0_in && alpha_0_in < 1.0)) {
            return SB_ERR_INVALID_ARG;
        }
        if (!std::isfinite(delta_grid_in) || !(delta_grid_in > 0.0 && delta_grid_in < 1.0)) {
            return SB_ERR_INVALID_ARG;
        }
        if (!std::isfinite(dab_gamma_in) || !(dab_gamma_in > 0.0 && dab_gamma_in <= 1.0)) {
            return SB_ERR_INVALID_ARG;
        }
        if (!std::isfinite(dab_u_cap_in) || dab_u_cap_in <= 0.0) {
            return SB_ERR_INVALID_ARG;
        }

        HorizonBoundInfo hb{};
        const int hrc = compute_theorem4_bound(
            dab_alpha_in, dab_a_in, dab_k_max_in, dab_k_max_in, require_level_alpha != 0, hb);
        if (hrc != SB_OK) {
            return hrc;
        }

        // Strict monotone grid validation (Wall H3 / ATK-04)
        for (std::size_t i = 0; i < m_in; ++i) {
            const double c = margins_in[i];
            if (!std::isfinite(c) || c < 0.0 || c >= c_max_in) {
                return SB_ERR_NONMONOTONE_GRID;
            }
            if (i > 0 && c <= margins_in[i - 1]) {
                return SB_ERR_NONMONOTONE_GRID;
            }
        }

        // Strict gain admissibility validation (Wall H3)
        const double lam_cap = (1.0 - SB_EPS_ULP) / (1.0 - alpha_grid_in);
        for (std::size_t j = 0; j < l_in; ++j) {
            const double g = gains_in[j];
            if (!std::isfinite(g) || g <= 0.0 || g > lam_cap) {
                return SB_ERR_OVERBET_GAIN;
            }
        }

        m = m_in;
        l = l_in;
        l_stride = ((l + 7U) / 8U) * 8U;
        c_max = c_max_in;
        alpha_grid = alpha_grid_in;
        alpha_0 = alpha_0_in;
        delta_grid = delta_grid_in;
        threshold_grid = round_up_ulp(1.0 / delta_grid_in, 16);
        inv_l = round_down_ulp(1.0 / static_cast<double>(l_in), 1);
        const double raw_slack = alpha_0_in - alpha_grid_in;
        transfer_budget = raw_slack <= 0.0 ? 0.0 : std::max(0.0, round_down_ulp(raw_slack, 4));

        dab_alpha = dab_alpha_in;
        dab_a = dab_a_in;
        dab_k_max = dab_k_max_in;
        dab_gamma = dab_gamma_in;
        dab_u_cap = dab_u_cap_in;
        dab_eps = 1e-12;
        dab_direct_mode = direct_mode;
        revoke_on_dab_alarm = revoke_on_alarm;

        for (std::size_t i = 0; i < m; ++i) {
            margins[i] = margins_in[i];
        }
        for (std::size_t j = 0; j < SB_MAX_L; ++j) {
            gains[j] = 0.0;
            gain_pass[j] = 1.0;
            gain_fail[j] = 1.0;
        }
        for (std::size_t j = 0; j < l; ++j) {
            gains[j] = gains_in[j];
            const double fp = 1.0 + gains_in[j] * alpha_grid;
            const double ff = 1.0 - gains_in[j] * (1.0 - alpha_grid);
            gain_pass[j] = fp <= 0.0 ? 0.0 : std::max(0.0, round_down_ulp(fp, 2));
            gain_fail[j] = ff <= 0.0 ? 0.0 : std::max(0.0, round_down_ulp(ff, 2));
        }
        return reset(0.0);
    }

    int reset(double b0) noexcept {
        if (!std::isfinite(b0) || b0 < 0.0) {
            return SB_ERR_INVALID_BARRIER;
        }
        step_count = 0;
        dab_s_mom = 0.0;
        dab_q_mom = 0.0;
        dab_evidence = 1.0;
        dab_b_curr = b0;
        dab_alarmed = 0;
        dab_alarm_step = 0;
        revoked_on_alarm = 0;
        initialized_b0 = 1;

        for (std::size_t i = 0; i < m; ++i) {
            mixtures[i] = 1.0;
            certified[i] = 0;
            cert_step[i] = 0;
            double* row = e_grid + i * l_stride;
            for (std::size_t j = 0; j < l_stride; ++j) {
                row[j] = (j < l) ? 1.0 : 0.0;
            }
        }
        return SB_OK;
    }

    void revoke_grid_certificates() noexcept {
        for (std::size_t i = 0; i < m; ++i) {
            mixtures[i] = 1.0;
            certified[i] = 0;
            cert_step[i] = 0;
            double* row = e_grid + i * l_stride;
            for (std::size_t j = 0; j < l_stride; ++j) {
                row[j] = (j < l) ? 1.0 : 0.0;
            }
        }
    }

    static double pairwise_sum_scalar(const double* row, std::size_t len) noexcept {
        if (len == 8) {
            const double a0 = row[0] + row[4];
            const double a1 = row[1] + row[5];
            const double a2 = row[2] + row[6];
            const double a3 = row[3] + row[7];
            const double b0 = a0 + a2;
            const double b1 = a1 + a3;
            return b0 + b1;
        }
        double buf[SB_MAX_L];
        for (std::size_t i = 0; i < len; ++i) {
            buf[i] = row[i];
        }
        std::size_t cur = len;
        while (cur > 1) {
            std::size_t nxt = 0;
            std::size_t i = 0;
            while (i + 1 < cur) {
                buf[nxt++] = buf[i] + buf[i + 1];
                i += 2;
            }
            if (i < cur) {
                buf[nxt++] = buf[i];
            }
            cur = nxt;
        }
        return cur == 1 ? buf[0] : 0.0;
    }

    // Binary search split index: margins[0..split-1] < y_loss, margins[split..m-1] >= y_loss
    std::size_t find_exceed_split(double y_loss) const noexcept {
        std::size_t lo = 0;
        std::size_t hi = m;
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1);
            if (y_loss > margins[mid]) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    void update_grid_scalar(double y_loss) noexcept {
        const std::size_t split = find_exceed_split(y_loss);
        for (std::size_t i = 0; i < m; ++i) {
            const double* fac = (i < split) ? gain_fail : gain_pass;
            double* row = e_grid + i * l_stride;
            for (std::size_t j = 0; j < l; ++j) {
                const double prod = row[j] * fac[j];
                row[j] = std::isfinite(prod) ? (prod > SB_EVIDENCE_CAP ? SB_EVIDENCE_CAP : prod)
                                             : SB_EVIDENCE_CAP;
            }
            const double mix = pairwise_sum_scalar(row, l) * inv_l;
            mixtures[i] = mix;
            if (!certified[i] && mix >= threshold_grid) {
                certified[i] = 1;
                cert_step[i] = step_count;
            }
        }
    }

#if defined(__AVX2__) || defined(__AVX512F__)
    void update_grid_avx2(double y_loss) noexcept {
        const std::size_t split = find_exceed_split(y_loss);
        const __m256d v_cap = _mm256_set1_pd(SB_EVIDENCE_CAP);
        if (l == 8) {
            const __m256d fp0 = _mm256_load_pd(gain_pass);
            const __m256d fp1 = _mm256_load_pd(gain_pass + 4);
            const __m256d ff0 = _mm256_load_pd(gain_fail);
            const __m256d ff1 = _mm256_load_pd(gain_fail + 4);

            auto run_range = [&](std::size_t start, std::size_t end, __m256d f0, __m256d f1) {
                for (std::size_t i = start; i < end; ++i) {
                    double* row = e_grid + i * l_stride;
                    __m256d e0 = _mm256_mul_pd(_mm256_load_pd(row), f0);
                    __m256d e1 = _mm256_mul_pd(_mm256_load_pd(row + 4), f1);
                    e0 = _mm256_min_pd(e0, v_cap);
                    e1 = _mm256_min_pd(e1, v_cap);
                    _mm256_store_pd(row, e0);
                    _mm256_store_pd(row + 4, e1);

                    // Exact matching pairwise sum order: ((0+4)+(2+6)) + ((1+5)+(3+7))
                    const __m256d s4 = _mm256_add_pd(e0, e1);
                    const __m128d lo2 = _mm256_castpd256_pd128(s4);
                    const __m128d hi2 = _mm256_extractf128_pd(s4, 1);
                    const __m128d s2 = _mm_add_pd(lo2, hi2);
                    const __m128d sh = _mm_unpackhi_pd(s2, s2);
                    const double sum = _mm_cvtsd_f64(_mm_add_sd(s2, sh));
                    const double mix = sum * inv_l;
                    mixtures[i] = mix;
                    if (!certified[i] && mix >= threshold_grid) {
                        certified[i] = 1;
                        cert_step[i] = step_count;
                    }
                }
            };
            run_range(0, split, ff0, ff1);
            run_range(split, m, fp0, fp1);
            return;
        }

        // General L (arbitrary non-multiple of 4)
        for (std::size_t i = 0; i < m; ++i) {
            const double* fac = (i < split) ? gain_fail : gain_pass;
            double* row = e_grid + i * l_stride;
            std::size_t j = 0;
            for (; j + 4 <= l; j += 4) {
                __m256d ev = _mm256_mul_pd(_mm256_loadu_pd(row + j), _mm256_loadu_pd(fac + j));
                ev = _mm256_min_pd(ev, v_cap);
                _mm256_storeu_pd(row + j, ev);
            }
            for (; j < l; ++j) {
                const double prod = row[j] * fac[j];
                row[j] = std::isfinite(prod) ? (prod > SB_EVIDENCE_CAP ? SB_EVIDENCE_CAP : prod)
                                             : SB_EVIDENCE_CAP;
            }
            const double mix = pairwise_sum_scalar(row, l) * inv_l;
            mixtures[i] = mix;
            if (!certified[i] && mix >= threshold_grid) {
                certified[i] = 1;
                cert_step[i] = step_count;
            }
        }
    }
#endif

#if defined(__AVX512F__)
    void update_grid_avx512(double y_loss) noexcept {
        const std::size_t split = find_exceed_split(y_loss);
        const __m512d v_cap = _mm512_set1_pd(SB_EVIDENCE_CAP);
        if (l == 8) {
            const __m512d vp = _mm512_load_pd(gain_pass);
            const __m512d vf = _mm512_load_pd(gain_fail);

            auto run_range = [&](std::size_t start, std::size_t end, __m512d vfac) {
                for (std::size_t i = start; i < end; ++i) {
                    double* row = e_grid + i * l_stride;
                    __m512d ev = _mm512_mul_pd(_mm512_load_pd(row), vfac);
                    ev = _mm512_min_pd(ev, v_cap);
                    _mm512_store_pd(row, ev);

                    // Exact matching pairwise sum order: ((0+4)+(2+6)) + ((1+5)+(3+7))
                    const __m256d lo4 = _mm512_castpd512_pd256(ev);
                    const __m256d hi4 = _mm512_extractf64x4_pd(ev, 1);
                    const __m256d s4 = _mm256_add_pd(lo4, hi4);
                    const __m128d lo2 = _mm256_castpd256_pd128(s4);
                    const __m128d hi2 = _mm256_extractf128_pd(s4, 1);
                    const __m128d s2 = _mm_add_pd(lo2, hi2);
                    const __m128d sh = _mm_unpackhi_pd(s2, s2);
                    const double sum = _mm_cvtsd_f64(_mm_add_sd(s2, sh));
                    const double mix = sum * inv_l;
                    mixtures[i] = mix;
                    if (!certified[i] && mix >= threshold_grid) {
                        certified[i] = 1;
                        cert_step[i] = step_count;
                    }
                }
            };
            run_range(0, split, vf);
            run_range(split, m, vp);
            return;
        }

        // Arbitrary L with masked AVX-512 tail
        const std::size_t full_blocks = l / 8U;
        const std::size_t tail = l % 8U;
        const __mmask8 tail_mask = tail > 0 ? static_cast<__mmask8>((1U << tail) - 1U) : 0;

        for (std::size_t i = 0; i < m; ++i) {
            const double* fac = (i < split) ? gain_fail : gain_pass;
            double* row = e_grid + i * l_stride;
            for (std::size_t b = 0; b < full_blocks; ++b) {
                const std::size_t off = b * 8U;
                __m512d ev = _mm512_mul_pd(_mm512_load_pd(row + off), _mm512_load_pd(fac + off));
                ev = _mm512_min_pd(ev, v_cap);
                _mm512_store_pd(row + off, ev);
            }
            if (tail > 0) {
                const std::size_t off = full_blocks * 8U;
                __m512d ev = _mm512_maskz_loadu_pd(tail_mask, row + off);
                __m512d fv = _mm512_maskz_loadu_pd(tail_mask, fac + off);
                ev = _mm512_min_pd(_mm512_mul_pd(ev, fv), v_cap);
                _mm512_mask_storeu_pd(row + off, tail_mask, ev);
            }
            const double mix = pairwise_sum_scalar(row, l) * inv_l;
            mixtures[i] = mix;
            if (!certified[i] && mix >= threshold_grid) {
                certified[i] = 1;
                cert_step[i] = step_count;
            }
        }
    }
#endif

    double predict_dab_bet(double b_curr) const noexcept {
        if (b_curr <= 0.0) {
            return 0.0;
        }
        const double cap_raw = (1.0 - SB_EPS_ULP) / b_curr;
        const double cap = std::max(0.0, round_down_ulp(cap_raw, 2));
        if (dab_direct_mode != 0) {
            return std::min(dab_u_cap, cap);
        }
        const double lam_k = std::max(dab_s_mom / (dab_q_mom + dab_eps), 0.0);
        double lam = std::min(lam_k, std::min(dab_u_cap, cap));
        lam = lam > 0.0 ? std::max(0.0, round_down_ulp(lam, 1)) : 0.0;
        if (lam * b_curr > 1.0) {
            lam = std::max(0.0, round_down_ulp(lam, 4));
        }
        return lam;
    }

    int step(int isa_mode, double b_next, double y_loss, double transfer_risk_in, DualStepOutput& out) noexcept {
        if (!initialized_b0) {
            return SB_ERR_INVALID_ARG;
        }
        if (!std::isfinite(b_next) || b_next < 0.0) {
            return SB_ERR_INVALID_BARRIER;
        }
        if (!std::isfinite(y_loss) || y_loss < 0.0) {
            return SB_ERR_INVALID_LOSS;
        }
        if (!std::isfinite(transfer_risk_in) || transfer_risk_in < 0.0) {
            return SB_ERR_INVALID_ARG;
        }

        // 1. Strictly F_t-measurable DAB step (predict before observing delta = b_next - b_prev)
        const double b_prev = dab_b_curr;
        const double lam_t = predict_dab_bet(b_prev);
        const double delta = b_next - b_prev;
        const double raw_fac = 1.0 + lam_t * delta;
        const double factor = raw_fac <= 0.0 ? 0.0 : std::max(0.0, round_down_ulp(raw_fac, 2));
        const double prod = dab_evidence * factor;
        if (std::isfinite(prod)) {
            dab_evidence = prod <= 0.0 ? 0.0 : std::max(0.0, round_down_ulp(prod, 2));
        } else {
            dab_evidence = SB_EVIDENCE_CAP;
        }

        ++step_count;
        const int rem = step_count < dab_k_max ? (dab_k_max - step_count) : 0;
        const double dab_thr = round_up_ulp(std::pow(dab_a, static_cast<double>(rem)) / dab_alpha, 4);
        if (dab_evidence >= dab_thr && !dab_alarmed) {
            dab_alarmed = 1;
            dab_alarm_step = step_count;
        }

        // Update moments strictly AFTER applying lam_t
        dab_s_mom = dab_gamma * dab_s_mom + delta;
        dab_q_mom = dab_gamma * dab_q_mom + delta * delta;
        dab_b_curr = b_next;

        // 2. Dispatch ISA for M x L zero-Bonferroni margin grid
        int resolved_isa = isa_mode;
        if (resolved_isa == SB_ISA_AUTO) {
            resolved_isa = detect_cpu_isa();
        }
        int used_isa = SB_ISA_SCALAR;

        if (dab_alarmed && revoke_on_dab_alarm != 0) {
            if (!revoked_on_alarm) {
                revoke_grid_certificates();
                revoked_on_alarm = 1;
            }
            out.step = step_count;
            out.dab_alarm = 1;
            out.certified_count = 0;
            out.deployed_margin_idx = -1;
            out.fallback_triggered = 1;
            out.isa_used = resolved_isa;
            out.dab_lam_used = lam_t;
            out.dab_evidence = dab_evidence;
            out.dab_threshold = dab_thr;
            out.deployed_margin = c_max;
            out.min_mixture = 1.0;
            out.max_mixture = 1.0;
            return SB_OK;
        }

#if defined(__AVX512F__)
        if (resolved_isa == SB_ISA_AVX512) {
            update_grid_avx512(y_loss);
            used_isa = SB_ISA_AVX512;
        } else
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
        if (resolved_isa == SB_ISA_AVX2) {
            update_grid_avx2(y_loss);
            used_isa = SB_ISA_AVX2;
        } else
#endif
        {
            update_grid_scalar(y_loss);
            used_isa = SB_ISA_SCALAR;
        }

        // 3. Conservative transfer eligibility check & smallest certified margin selection
        const double risk_up = transfer_risk_in > 0.0 ? round_up_ulp(transfer_risk_in, 8) : 0.0;
        const bool risk_ok = (risk_up <= transfer_budget);
        int cert_cnt = 0;
        int best_idx = -1;
        double min_mix = mixtures[0];
        double max_mix = mixtures[0];
        for (std::size_t i = 0; i < m; ++i) {
            const double mx = mixtures[i];
            if (mx < min_mix) min_mix = mx;
            if (mx > max_mix) max_mix = mx;
            if (certified[i]) {
                ++cert_cnt;
                if (best_idx < 0 && risk_ok) {
                    best_idx = static_cast<int>(i);
                }
            }
        }

        out.step = step_count;
        out.dab_alarm = dab_alarmed;
        out.certified_count = cert_cnt;
        out.deployed_margin_idx = best_idx;
        out.fallback_triggered = (best_idx < 0) ? 1 : 0;
        out.isa_used = used_isa;
        out.dab_lam_used = lam_t;
        out.dab_evidence = dab_evidence;
        out.dab_threshold = dab_thr;
        out.deployed_margin = (best_idx >= 0) ? margins[best_idx] : c_max;
        out.min_mixture = min_mix;
        out.max_mixture = max_mix;
        return SB_OK;
    }
};

}  // namespace safebarrier

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
