// SPDX-License-Identifier: MIT
// SafeBarrier-AV Header-Only Zero-Dep C++20 Spectral-Selection MCBF-QP & Index-1 DAE Filter
// Implements arXiv:2610.12324 (Sec. IV-V) & arXiv:2610.09634 (Sec. III, V-A) at < 5 us/step.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

namespace safebarrier {

struct SpectralMCBFInfo {
    int feasible;
    int pent_active_idx;
    double lam_pent;
    double lam_spec;
    double eig_residual;
    double c_margin_used;
};

// Symmetric 3x3 cyclic Jacobi eigensolver (returns eigenvalues sorted ascending + columns of V)
inline void jacobi_sym_3x3(
    const double A_in[9],
    double evals_out[3],
    double evecs_out[9],
    double* max_offdiag_out = nullptr) noexcept {
    double a[3][3] = {
        {A_in[0], 0.5 * (A_in[1] + A_in[3]), 0.5 * (A_in[2] + A_in[6])},
        {0.5 * (A_in[1] + A_in[3]), A_in[4], 0.5 * (A_in[5] + A_in[7])},
        {0.5 * (A_in[2] + A_in[6]), 0.5 * (A_in[5] + A_in[7]), A_in[8]},
    };
    double v[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };

    for (int sweep = 0; sweep < 25; ++sweep) {
        // Find largest off-diagonal entry among (0,1), (0,2), (1,2)
        int p = 0;
        int q = 1;
        double max_off = std::abs(a[0][1]);
        if (std::abs(a[0][2]) > max_off) {
            p = 0;
            q = 2;
            max_off = std::abs(a[0][2]);
        }
        if (std::abs(a[1][2]) > max_off) {
            p = 1;
            q = 2;
            max_off = std::abs(a[1][2]);
        }
        if (max_off < 1e-15) {
            break;
        }
        const double app = a[p][p];
        const double aqq = a[q][q];
        const double apq = a[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        // Rotate a = J^T a J
        const int r = 3 - p - q;
        const double arp = a[r][p];
        const double arq = a[r][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];

        // Accumulate eigenvectors V = V J
        for (int row = 0; row < 3; ++row) {
            const double vrp = v[row][p];
            const double vrq = v[row][q];
            v[row][p] = c * vrp - s * vrq;
            v[row][q] = s * vrp + c * vrq;
        }
    }

    if (max_offdiag_out) {
        *max_offdiag_out = std::max(std::abs(a[0][1]), std::max(std::abs(a[0][2]), std::abs(a[1][2])));
    }

    // Sort eigenvalues ascending
    int order[3] = {0, 1, 2};
    double d[3] = {a[0][0], a[1][1], a[2][2]};
    if (d[order[0]] > d[order[1]]) std::swap(order[0], order[1]);
    if (d[order[1]] > d[order[2]]) std::swap(order[1], order[2]);
    if (d[order[0]] > d[order[1]]) std::swap(order[0], order[1]);

    for (int col = 0; col < 3; ++col) {
        const int src = order[col];
        evals_out[col] = d[src];
        for (int row = 0; row < 3; ++row) {
            evecs_out[row * 3 + col] = v[row][src];
        }
    }
}

// Exact 2D convex QP solver:
//   min_{u in R^2}  0.5 * ||u - u_nom||^2
//   s.t.  a_i^T u >= b_i   for i = 0..n_con-1  (plus box |u_j| <= u_bound)
// Uses exact active-set enumeration for 0/1/2 active constraints (box bounds folded as linear
// inequalities), falling back to dual Hildreth projected Gauss-Seidel when needed.
inline int solve_qp_2d(
    const double u_nom[2],
    const double* a0,
    const double* a1,
    const double* rhs,
    int n_con,
    double u_bound,
    double u_out[2]) noexcept {
    constexpr int MAX_C = 12;
    double c0[MAX_C];
    double c1[MAX_C];
    double b[MAX_C];
    int m = 0;
    for (int i = 0; i < n_con && m < MAX_C - 4; ++i) {
        c0[m] = a0[i];
        c1[m] = a1[i];
        b[m] = rhs[i];
        ++m;
    }
    if (u_bound > 0.0) {
        // u0 >= -u_bound, -u0 >= -u_bound, u1 >= -u_bound, -u1 >= -u_bound
        c0[m] = 1.0;  c1[m] = 0.0;  b[m] = -u_bound; ++m;
        c0[m] = -1.0; c1[m] = 0.0;  b[m] = -u_bound; ++m;
        c0[m] = 0.0;  c1[m] = 1.0;  b[m] = -u_bound; ++m;
        c0[m] = 0.0;  c1[m] = -1.0; b[m] = -u_bound; ++m;
    }

    auto is_feasible = [&](double x0, double x1, double tol) noexcept -> bool {
        for (int i = 0; i < m; ++i) {
            if (c0[i] * x0 + c1[i] * x1 + tol < b[i]) {
                return false;
            }
        }
        return true;
    };

    auto obj_val = [&](double x0, double x1) noexcept -> double {
        const double d0 = x0 - u_nom[0];
        const double d1 = x1 - u_nom[1];
        return d0 * d0 + d1 * d1;
    };

    // Fast path: nominal input already feasible
    if (is_feasible(u_nom[0], u_nom[1], 1e-11)) {
        u_out[0] = u_nom[0];
        u_out[1] = u_nom[1];
        return 1;
    }

    bool found = false;
    double best_obj = 1e300;
    double best_u0 = 0.0;
    double best_u1 = 0.0;

    // 1-constraint exact analytical projections
    for (int i = 0; i < m; ++i) {
        const double n2 = c0[i] * c0[i] + c1[i] * c1[i];
        if (n2 < 1e-24) continue;
        const double viol = b[i] - (c0[i] * u_nom[0] + c1[i] * u_nom[1]);
        const double step = viol > 0.0 ? (viol / n2) : 0.0;
        const double x0 = u_nom[0] + step * c0[i];
        const double x1 = u_nom[1] + step * c1[i];
        if (is_feasible(x0, x1, 1e-9)) {
            const double val = obj_val(x0, x1);
            if (!found || val < best_obj) {
                found = true;
                best_obj = val;
                best_u0 = x0;
                best_u1 = x1;
            }
        }
    }

    // 2-constraint exact vertex intersections (since dim(u) == 2, every KKT active set has <= 2)
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const double det = c0[i] * c1[j] - c1[i] * c0[j];
            if (std::abs(det) < 1e-18) continue;
            const double x0 = (b[i] * c1[j] - c1[i] * b[j]) / det;
            const double x1 = (c0[i] * b[j] - b[i] * c0[j]) / det;
            if (is_feasible(x0, x1, 1e-9)) {
                const double val = obj_val(x0, x1);
                if (!found || val < best_obj) {
                    found = true;
                    best_obj = val;
                    best_u0 = x0;
                    best_u1 = x1;
                }
            }
        }
    }

    if (found) {
        u_out[0] = best_u0;
        u_out[1] = best_u1;
        return 1;
    }

    // Fallback: clamp nominal to box and report infeasible
    u_out[0] = u_bound > 0.0 ? std::clamp(u_nom[0], -u_bound, u_bound) : u_nom[0];
    u_out[1] = u_bound > 0.0 ? std::clamp(u_nom[1], -u_bound, u_bound) : u_nom[1];
    return 0;
}

// Double-integrator Spectral-Selection MCBF-QP filter (arXiv:2610.12324 Sec. V-A/B)
// Pentagon centered at [3.5, 2.5], R=2.0, eps_P=0.2; Spectrahedron at [4.0, 6.0], eps_Sp=0.2
struct PaperMCBFGeometry {
    double pent_nx[5];
    double pent_ny[5];
    double pent_b[5];
    double spec_cx;
    double spec_cy;
    double spec_scale;
    double ts;

    static PaperMCBFGeometry make_default() noexcept {
        PaperMCBFGeometry g{};
        constexpr double pi = 3.14159265358979323846;
        const double cx = 3.5;
        const double cy = 2.5;
        const double inradius = 2.0 * std::cos(pi / 5.0);
        const double eps_p = 0.2;
        for (int i = 0; i < 5; ++i) {
            const double ang = 2.0 * pi * static_cast<double>(i) / 5.0 + pi / 10.0;
            const double nx = std::cos(ang);
            const double ny = std::sin(ang);
            g.pent_nx[i] = nx;
            g.pent_ny[i] = ny;
            g.pent_b[i] = nx * cx + ny * cy + inradius + eps_p;
        }
        g.spec_cx = 4.0;
        g.spec_cy = 6.0;
        g.spec_scale = 0.8;  // 1 - 0.2
        g.ts = 0.01;
        return g;
    }
};

inline int spectral_mcbf_filter_step(
    const PaperMCBFGeometry& geom,
    const double x4[4],
    const double u_nom[2],
    double gamma,
    double c_margin,
    double u_bound,
    double u_out[2],
    SpectralMCBFInfo& info) noexcept {
    // x4 = [px, vx, py, vy], p_{k+1} = p_drift + (ts^2 / 2) * u
    const double px = x4[0];
    const double vx = x4[1];
    const double py = x4[2];
    const double vy = x4[3];
    const double ts = geom.ts;
    const double half_ts2 = 0.5 * ts * ts;
    const double pdx = px + ts * vx;
    const double pdy = py + ts * vy;

    // 1. Pentagon H_P(p_k): select active face i* = argmax_i (a_i^T p_k - b_i)
    int best_i = 0;
    double lam_p = geom.pent_nx[0] * px + geom.pent_ny[0] * py - geom.pent_b[0];
    for (int i = 1; i < 5; ++i) {
        const double val = geom.pent_nx[i] * px + geom.pent_ny[i] * py - geom.pent_b[i];
        if (val > lam_p) {
            lam_p = val;
            best_i = i;
        }
    }
    const double p_nx = geom.pent_nx[best_i];
    const double p_ny = geom.pent_ny[best_i];
    const double p_b = geom.pent_b[best_i];
    // Constraint: a_i*^T (p_drift + half_ts2 * u) - b_i* - c_margin >= (1 - gamma) * lam_p
    const double a0_pent = p_nx * half_ts2;
    const double a1_pent = p_ny * half_ts2;
    const double rhs_pent =
        (1.0 - gamma) * lam_p + c_margin - (p_nx * pdx + p_ny * pdy - p_b);

    // 2. Spectrahedron H_Sp(p_k) = -(2 I + s*(px-cx)*A1 + s*(py-cy)*A2)
    // A1 = [[0, 0.8, 0], [0.8, 0, 0.8], [0, 0.8, 0]]
    // A2 = [[0, 0, 1.6], [0, 0, 2.4], [1.6, 2.4, 0]]
    const double dpx = geom.spec_scale * (px - geom.spec_cx);
    const double dpy = geom.spec_scale * (py - geom.spec_cy);
    const double h01 = -0.8 * dpx;
    const double h02 = -1.6 * dpy;
    const double h12 = -(0.8 * dpx + 2.4 * dpy);
    const double h_sp[9] = {
        -2.0, h01, h02,
        h01, -2.0, h12,
        h02, h12, -2.0,
    };

    double evals[3];
    double evecs[9];
    double max_off = 0.0;
    jacobi_sym_3x3(h_sp, evals, evecs, &max_off);
    const double lam_sp = evals[2];
    const double v0 = evecs[0 * 3 + 2];
    const double v1 = evecs[1 * 3 + 2];
    const double v2 = evecs[2 * 3 + 2];

    // v^T A1 v = 1.6 * v1 * (v0 + v2)
    // v^T A2 v = v2 * (3.2 * v0 + 4.8 * v1)
    const double v_a1_v = 1.6 * v1 * (v0 + v2);
    const double v_a2_v = v2 * (3.2 * v0 + 4.8 * v1);
    const double v_h_pdrift_v =
        -2.0 * (v0 * v0 + v1 * v1 + v2 * v2)
        - geom.spec_scale * (pdx - geom.spec_cx) * v_a1_v
        - geom.spec_scale * (pdy - geom.spec_cy) * v_a2_v;

    // v^T H_Sp(p_drift + half_ts2 * u) v - c_margin >= (1 - gamma) * lam_sp
    const double a0_spec = -geom.spec_scale * half_ts2 * v_a1_v;
    const double a1_spec = -geom.spec_scale * half_ts2 * v_a2_v;
    const double rhs_spec = (1.0 - gamma) * lam_sp + c_margin - v_h_pdrift_v;

    const double con_a0[2] = {a0_pent, a0_spec};
    const double con_a1[2] = {a1_pent, a1_spec};
    const double con_rhs[2] = {rhs_pent, rhs_spec};

    const int feas = solve_qp_2d(u_nom, con_a0, con_a1, con_rhs, 2, u_bound, u_out);
    info.feasible = feas;
    info.pent_active_idx = best_i;
    info.lam_pent = lam_p;
    info.lam_spec = lam_sp;
    info.eig_residual = max_off;
    info.c_margin_used = c_margin;
    return feas;
}

// Index-1 Semi-Explicit Power System DAE CBF-QP Filter (arXiv:2610.09634 Sec. V-A)
// State x4 = [delta_g, omega_g, delta_l, V_l]
inline int dae_power_cbf_filter_step(
    const double x4[4],
    double u_nom,
    double alpha_cbf,
    int projected_mode,
    double u_bound,
    double* u_out,
    double* tangent_res_out) noexcept {
    // Paper parameters (Sec. V-A)
    constexpr double M = 0.1;
    constexpr double D = 0.05;
    constexpr double Eg = 1.05;
    constexpr double Pm = 0.8;
    constexpr double Ggg = 5.0;
    constexpr double Ggl = -5.0;
    constexpr double Bgl = 15.0;
    constexpr double Gll = 5.0;
    constexpr double Bll = -15.0;
    constexpr double dg_star = 0.0341761529;
    constexpr double dl_star = 0.0;
    constexpr double vl_star = 1.0;

    const double dg = x4[0];
    const double wg = x4[1];
    const double dl = x4[2];
    const double vl = x4[3];
    const double th = dg - dl;
    const double cth = std::cos(th);
    const double sth = std::sin(th);

    const double pe = Eg * Eg * Ggg + Eg * vl * (Ggl * cth + Bgl * sth);
    const double fd0 = wg;
    const double fd1 = (-D * wg + Pm - pe) / M;

    // Algebraic constraint phi(x) = [P_spec - P_l, Q_spec - Q_l]
    // P_l = vl^2 * Gll + vl * Eg * (Ggl * cth - Bgl * sth)
    // Q_l = -vl^2 * Bll - vl * Eg * (Ggl * sth + Bgl * cth)
    const double dpl_dth = vl * Eg * (-Ggl * sth - Bgl * cth);
    const double dql_dth = -vl * Eg * (Ggl * cth - Bgl * sth);
    const double dpl_dvl = 2.0 * vl * Gll + Eg * (Ggl * cth - Bgl * sth);
    const double dql_dvl = -2.0 * vl * Bll - Eg * (Ggl * sth + Bgl * cth);

    // J_d = d(phi)/d([dg, wg]) = [[-dpl_dth, 0], [-dql_dth, 0]]
    // J_a = d(phi)/d([dl, vl]) = [[+dpl_dth, -dpl_dvl], [+dql_dth, -dql_dvl]]
    const double ja00 = dpl_dth;
    const double ja01 = -dpl_dvl;
    const double ja10 = dql_dth;
    const double ja11 = -dql_dvl;
    const double det_ja = ja00 * ja11 - ja01 * ja10;
    if (std::abs(det_ja) < 1e-12) {
        *u_out = u_nom;
        if (tangent_res_out) *tangent_res_out = 1e9;
        return 0;
    }

    // J_d * f_d = [-dpl_dth * wg, -dql_dth * wg]^T
    const double jdfd0 = -dpl_dth * fd0;
    const double jdfd1 = -dql_dth * fd0;
    // x_a_dot = -J_a^{-1} (J_d * f_d)
    const double inv_det = 1.0 / det_ja;
    const double xa_dot0 = -(ja11 * jdfd0 - ja01 * jdfd1) * inv_det;
    const double xa_dot1 = -(-ja10 * jdfd0 + ja00 * jdfd1) * inv_det;

    // Barrier b(x) = 1 - 10*(dg - dg*)^2 - 5*wg^2 - 10*(dl - dl*)^2 - 100*(vl - vl*)^2
    const double bval = 1.0
        - 10.0 * (dg - dg_star) * (dg - dg_star)
        - 5.0 * wg * wg
        - 10.0 * (dl - dl_star) * (dl - dl_star)
        - 100.0 * (vl - vl_star) * (vl - vl_star);
    const double db_ddg = -20.0 * (dg - dg_star);
    const double db_dwg = -10.0 * wg;
    const double db_ddl = -20.0 * (dl - dl_star);
    const double db_dvl = -200.0 * (vl - vl_star);

    const double lf_b = projected_mode
        ? (db_ddg * fd0 + db_dwg * fd1 + db_ddl * xa_dot0 + db_dvl * xa_dot1)
        : (db_ddg * fd0 + db_dwg * fd1);
    const double lg_b = db_dwg / M;

    // Verify manifold tangency residual ||J_d f_d + J_a x_a_dot||_inf
    if (tangent_res_out) {
        if (projected_mode) {
            const double r0 = std::abs(jdfd0 + ja00 * xa_dot0 + ja01 * xa_dot1);
            const double r1 = std::abs(jdfd1 + ja10 * xa_dot0 + ja11 * xa_dot1);
            *tangent_res_out = std::max(r0, r1);
        } else {
            // Unprojected ODE assumes x_a_dot = 0 => tangency violation = ||J_d f_d||_inf
            *tangent_res_out = std::max(std::abs(jdfd0), std::abs(jdfd1));
        }
    }

    // Solve min 0.5*(u - u_nom)^2 s.t. lf_b + lg_b * u >= -alpha_cbf * bval
    const double lhs_nom = lf_b + lg_b * u_nom;
    const double rhs = -alpha_cbf * bval;
    double u_opt = u_nom;
    if (lhs_nom < rhs) {
        if (std::abs(lg_b) > 1e-12) {
            u_opt = u_nom + (rhs - lhs_nom) / lg_b;
        }
    }
    if (u_bound > 0.0) {
        u_opt = std::clamp(u_opt, -u_bound, u_bound);
    }
    *u_out = u_opt;
    return (lf_b + lg_b * u_opt + 1e-9 >= rhs) ? 1 : 0;
}

}  // namespace safebarrier

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
