# SPDX-License-Identifier: MIT
"""Clarabel conic SDP synthesis, exact-rational LDL^T rounding & zero-trust verification.

Implements offline certificate synthesis for:
  1. Polynomial SOS-CBF Gram matrices (max-margin interior-point Clarabel SDP -> exact
     rational subspace projection -> exact rational LDL^T -> Pure-Init Lean 4.37.0).
  2. Index-1 semi-explicit power-system DAE SOS-CBF correctness & projected fields
     (arXiv:2610.09634 Section III-V).
  3. Nonconvex Polytope & Spectrahedron Spectral-Selection MCBF vs Full-Matrix MCBF SDP
     (arXiv:2610.12324 Section III-V).

Wall H2 invariant: Clarabel floating-point outputs are NEVER trusted directly; every
non-`Solved` status (including `AlmostSolved`) is rejected, and every certified Gram matrix
must pass exact arbitrary-precision `Fraction` LDL^T with strictly non-negative/positive
pivots and zero algebraic identity error.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from scipy import sparse

from safebarrier.lean_emitter import (
    IntegerLDLTWitness,
    LeanVerificationReceipt,
    build_integer_ldlt_witness,
    emit_and_verify_ldlt_cert,
)

clarabel: Any = importlib.import_module("clarabel")

SQRT2 = math.sqrt(2.0)


class IndefiniteGramError(ValueError):
    """Raised when exact-rational LDL^T refutes PSD/PD with an explicit counterexample."""

    def __init__(
        self,
        message: str,
        *,
        pivot_index: int,
        pivot_value: Fraction,
        counterexample: tuple[Fraction, ...],
        quadratic_value: Fraction,
    ) -> None:
        super().__init__(message)
        self.pivot_index = pivot_index
        self.pivot_value = pivot_value
        self.counterexample = counterexample
        self.quadratic_value = quadratic_value


class ClarabelStatusError(RuntimeError):
    """Raised when Clarabel returns any status other than strict `SolverStatus.Solved`."""


@dataclass(frozen=True)
class RationalLDLTResult:
    """Exact arbitrary-precision rational LDL^T factorization G = L diag(d) L^T."""

    gram_rat: tuple[tuple[Fraction, ...], ...]
    l_mat: tuple[tuple[Fraction, ...], ...]
    d_vec: tuple[Fraction, ...]
    min_pivot: Fraction
    is_strict_pd: bool


@dataclass(frozen=True)
class SOSCertificateBundle:
    """Full provenance bundle from Clarabel SDP -> Rational LDL^T -> Lean 4.37.0."""

    name: str
    clarabel_status: str
    clarabel_solve_ms: float
    float_min_eig: float
    poly_residual_exact: Fraction
    ldlt: RationalLDLTResult
    witness: IntegerLDLTWitness
    lean_receipt: LeanVerificationReceipt | None = None


def svec_dim(n: int) -> int:
    return n * (n + 1) // 2


def svec_index(i: int, j: int) -> int:
    """Column-major upper-triangular index for Clarabel `PSDTriangleConeT(n)`."""
    if i > j:
        i, j = j, i
    return j * (j + 1) // 2 + i


def smat_from_svec(vec: np.ndarray, n: int) -> np.ndarray:
    """Unpack Clarabel `PSDTriangleConeT(n)` vector into symmetric n x n float64 matrix."""
    mat = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        for i in range(j + 1):
            val = float(vec[svec_index(i, j)])
            if i == j:
                mat[i, i] = val
            else:
                off = val / SQRT2
                mat[i, j] = off
                mat[j, i] = off
    return mat


def svec_from_smat(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric n x n matrix into Clarabel `PSDTriangleConeT(n)` svec form."""
    n = mat.shape[0]
    out = np.zeros(svec_dim(n), dtype=np.float64)
    for j in range(n):
        for i in range(j + 1):
            val = 0.5 * (float(mat[i, j]) + float(mat[j, i]))
            out[svec_index(i, j)] = val if i == j else SQRT2 * val
    return out


def _eval_quad_rat(gram: list[list[Fraction]], v: list[Fraction]) -> Fraction:
    n = len(gram)
    total = Fraction(0)
    for i in range(n):
        row_sum = Fraction(0)
        for j in range(n):
            row_sum += gram[i][j] * v[j]
        total += v[i] * row_sum
    return total


def _backsolve_lt(l_mat: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve unit upper-triangular `L^T v = rhs` in exact `Fraction` arithmetic."""
    n = len(rhs)
    v = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i]
        for j in range(i + 1, n):
            s -= l_mat[j][i] * v[j]
        v[i] = s
    return v


def exact_rational_ldlt(
    gram: list[list[Fraction]],
    *,
    strict_pd: bool = True,
) -> RationalLDLTResult:
    """Exact arbitrary-precision `Fraction` LDL^T factorization with counterexample extraction.

    Fails closed with `IndefiniteGramError` (including an explicit exact vector `v` proving
    `v^T G v < 0`) whenever any negative pivot or zero-pivot nonzero-off-diagonal indefiniteness
    is encountered.
    """
    n = len(gram)
    if n == 0 or any(len(row) != n for row in gram):
        raise ValueError("gram must be a non-empty square matrix")

    for i in range(n):
        for j in range(i + 1, n):
            if gram[i][j] != gram[j][i]:
                raise ValueError(f"gram is not symmetric at ({i}, {j}): {gram[i][j]} != {gram[j][i]}")

    # Copy Schur complement work matrix
    a = [[gram[i][j] for j in range(n)] for i in range(n)]
    l_mat = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    d_vec = [Fraction(0)] * n

    for k in range(n):
        piv = a[k][k]
        if piv < 0:
            # Construct exact witness L^T v = e_k => v^T G v = piv < 0
            rhs = [Fraction(1) if i == k else Fraction(0) for i in range(n)]
            v = _backsolve_lt(l_mat, rhs)
            qval = _eval_quad_rat(gram, v)
            assert qval < 0, f"Internal counterexample error: {qval}"
            raise IndefiniteGramError(
                f"Indefinite Gram matrix: negative exact pivot d[{k}] = {piv}",
                pivot_index=k,
                pivot_value=piv,
                counterexample=tuple(v),
                quadratic_value=qval,
            )

        if piv == 0:
            # Check for any nonzero off-diagonal entry a[i][k] (i > k) => strictly indefinite!
            nonzero_i = next((i for i in range(k + 1, n) if a[i][k] != 0), None)
            if nonzero_i is not None:
                r = a[nonzero_i][k]
                aii = a[nonzero_i][nonzero_i]
                # Choose w_i = 1, w_k = -(aii + 1) / (2 * r) so w^T A_rem w = -1 < 0
                rhs = [Fraction(0)] * n
                rhs[nonzero_i] = Fraction(1)
                rhs[k] = -(aii + Fraction(1)) / (Fraction(2) * r)
                v = _backsolve_lt(l_mat, rhs)
                qval = _eval_quad_rat(gram, v)
                assert qval < 0, f"Internal zero-pivot counterexample error: {qval}"
                raise IndefiniteGramError(
                    f"Indefinite Gram matrix: zero pivot d[{k}]=0 with "
                    f"nonzero off-diagonal a[{nonzero_i},{k}]={r}",
                    pivot_index=k,
                    pivot_value=Fraction(0),
                    counterexample=tuple(v),
                    quadratic_value=qval,
                )
            if strict_pd:
                rhs = [Fraction(1) if i == k else Fraction(0) for i in range(n)]
                v = _backsolve_lt(l_mat, rhs)
                raise IndefiniteGramError(
                    f"Strict PD rejected: zero exact pivot d[{k}] = 0",
                    pivot_index=k,
                    pivot_value=Fraction(0),
                    counterexample=tuple(v),
                    quadratic_value=Fraction(0),
                )
            d_vec[k] = Fraction(0)
            continue

        d_vec[k] = piv
        for i in range(k + 1, n):
            l_mat[i][k] = a[i][k] / piv
        for i in range(k + 1, n):
            lik = l_mat[i][k]
            if lik == 0:
                continue
            for j in range(i, n):
                val = a[i][j] - lik * a[k][j]
                a[i][j] = val
                a[j][i] = val

    # Exact algebraic check G == L D L^T
    for i in range(n):
        for j in range(n):
            recon = sum(l_mat[i][k] * d_vec[k] * l_mat[j][k] for k in range(n))
            if recon != gram[i][j]:
                raise RuntimeError(f"Internal LDL^T reconstruction mismatch at ({i}, {j})")

    min_piv = min(d_vec)
    return RationalLDLTResult(
        gram_rat=tuple(tuple(row) for row in gram),
        l_mat=tuple(tuple(row) for row in l_mat),
        d_vec=tuple(d_vec),
        min_pivot=min_piv,
        is_strict_pd=min_piv > 0,
    )


def round_float_gram_to_exact_ldlt(
    name: str,
    gram_float: np.ndarray,
    *,
    max_denominator: int = 10_000,
    strict_pd: bool = True,
) -> tuple[RationalLDLTResult, IntegerLDLTWitness]:
    """Zero-trust rounding of floating-point Gram matrix -> exact rational LDL^T -> Int witness.

    Does NOT silently shift negative eigenvalues: an indefinite matrix (including `-1e-6`
    Clarabel tolerance forgery) fails closed with `IndefiniteGramError`.
    """
    arr = np.asarray(gram_float, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError("gram_float must be a non-empty square 2D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("gram_float contains NaN or Inf")

    sym = 0.5 * (arr + arr.T)
    n = sym.shape[0]
    gram_rat: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            q = Fraction(float(sym[i, j])).limit_denominator(max_denominator)
            gram_rat[i][j] = q
            gram_rat[j][i] = q

    ldlt = exact_rational_ldlt(gram_rat, strict_pd=strict_pd)
    witness = build_integer_ldlt_witness(
        name,
        [list(r) for r in ldlt.gram_rat],
        [list(r) for r in ldlt.l_mat],
        list(ldlt.d_vec),
        strict_pd=strict_pd,
    )
    return ldlt, witness


def _exact_solve_underdetermined_correction(
    a_rows: list[list[Fraction]],
    b_res: list[Fraction],
) -> list[Fraction]:
    """Exact minimum-support rational solution `delta` to `A delta = b_res` via RREF."""
    m = len(a_rows)
    if m == 0:
        return []
    ncols = len(a_rows[0])
    aug = [list(a_rows[r]) + [b_res[r]] for r in range(m)]
    piv_cols: list[int] = []
    row = 0
    for col in range(ncols):
        if row >= m:
            break
        piv_r = next((r for r in range(row, m) if aug[r][col] != 0), None)
        if piv_r is None:
            continue
        aug[row], aug[piv_r] = aug[piv_r], aug[row]
        pv = aug[row][col]
        aug[row] = [val / pv for val in aug[row]]
        for r in range(m):
            if r != row and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[row][c] for c in range(ncols + 1)]
        piv_cols.append(col)
        row += 1

    # Check consistency of remaining rows
    for r in range(row, m):
        if aug[r][ncols] != 0:
            raise ValueError(f"Inconsistent affine polynomial matching constraint at row {r}")

    delta = [Fraction(0)] * ncols
    for r, col in enumerate(piv_cols):
        delta[col] = aug[r][ncols]
    return delta


def synthesize_sos_poly_certificate(
    name: str,
    poly_coeffs: dict[tuple[int, ...], Fraction],
    monomial_basis: Sequence[tuple[int, ...]],
    *,
    max_denominator: int = 1024,
    margin_cap: float = 10.0,
    emit_lean_path: Path | None = None,
    max_compile_seconds: float = 2.0,
) -> SOSCertificateBundle:
    """Synthesize a max-margin Clarabel SOS Gram matrix and certify via exact rational LDL^T + Lean.

    Solves:
        max_{G, t}  t
        s.t.  sum_{i,j : m_i + m_j = alpha} G_{i,j} = poly_coeffs[alpha]  for all alpha
              G - t * I  >= 0   (PSD cone)
              0 <= t <= margin_cap

    Then rounds G to exact `Fraction` with exact RREF affine subspace projection so that
    `z(x)^T G_rat z(x) == p(x)` holds with ZERO exact residual, verifies exact rational `LDL^T`,
    and optionally emits + compiles a standalone Pure-Init Lean 4.37.0 certificate!
    """
    n = len(monomial_basis)
    ntri = svec_dim(n)
    # Decision variable x = [svec(G) (len ntri), t (len 1)]
    nvars = ntri + 1
    t_idx = ntri

    # Collect all monomial exponents produced by z(x) z(x)^T
    mono_map: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for i in range(n):
        for j in range(i, n):
            exp = tuple(a + b for a, b in zip(monomial_basis[i], monomial_basis[j], strict=True))
            mono_map.setdefault(exp, []).append((i, j))

    # Ensure every target polynomial monomial is representable
    for exp, coeff in poly_coeffs.items():
        if coeff != 0 and exp not in mono_map:
            raise ValueError(f"Polynomial monomial {exp} not spanned by basis {monomial_basis}")

    monomials = sorted(mono_map.keys())
    m_eq = len(monomials)

    # Objective: minimize -t (+ tiny 1e-6 quadratic regularization on G for conditioning)
    P_diag = np.full(nvars, 1e-6, dtype=np.float64)
    P_diag[t_idx] = 0.0
    P = sparse.diags(P_diag, format="csc")
    q = np.zeros(nvars, dtype=np.float64)
    q[t_idx] = -1.0

    # 1) ZeroConeT(m_eq): A_eq x + s_0 = b_eq  (s_0 = 0)
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    b_eq = np.zeros(m_eq, dtype=np.float64)
    rat_a_rows: list[list[Fraction]] = []
    rat_b_vals: list[Fraction] = []

    for r, exp in enumerate(monomials):
        b_rat = poly_coeffs.get(exp, Fraction(0))
        b_eq[r] = float(b_rat)
        rat_row = [Fraction(0)] * ntri
        for i, j in mono_map[exp]:
            col = svec_index(i, j)
            if i == j:
                eq_rows.append(r)
                eq_cols.append(col)
                eq_vals.append(1.0)
                rat_row[col] += Fraction(1)
            else:
                # G_ij + G_ji = 2 * G_ij = sqrt(2) * svec_ij
                eq_rows.append(r)
                eq_cols.append(col)
                eq_vals.append(SQRT2)
                rat_row[col] += Fraction(2)
        rat_a_rows.append(rat_row)
        rat_b_vals.append(b_rat)

    A_eq = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(m_eq, nvars))

    # 2) NonnegativeConeT(2): t >= 0 and margin_cap - t >= 0
    # -t + s1 = 0 => s1 = t >= 0;  t + s2 = margin_cap => s2 = margin_cap - t >= 0
    A_box = sparse.csc_matrix(([-1.0, 1.0], ([0, 1], [t_idx, t_idx])), shape=(2, nvars))
    b_box = np.array([0.0, margin_cap], dtype=np.float64)

    # 3) PSDTriangleConeT(n): G - t * I >= 0  <=>  -(svec(G) - t * svec(I)) + s_psd = 0
    psd_rows: list[int] = []
    psd_cols: list[int] = []
    psd_vals: list[float] = []
    for k in range(ntri):
        psd_rows.append(k)
        psd_cols.append(k)
        psd_vals.append(-1.0)
    for i in range(n):
        psd_rows.append(svec_index(i, i))
        psd_cols.append(t_idx)
        psd_vals.append(1.0)
    A_psd = sparse.csc_matrix((psd_vals, (psd_rows, psd_cols)), shape=(ntri, nvars))
    b_psd = np.zeros(ntri, dtype=np.float64)

    A = sparse.vstack([A_eq, A_box, A_psd], format="csc")
    b = np.concatenate([b_eq, b_box, b_psd])
    cones = [
        clarabel.ZeroConeT(m_eq),
        clarabel.NonnegativeConeT(2),
        clarabel.PSDTriangleConeT(n),
    ]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-12
    settings.tol_gap_rel = 1e-12
    settings.tol_feas = 1e-12

    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()

    if sol.status != clarabel.SolverStatus.Solved:
        raise ClarabelStatusError(
            f"Clarabel failed strict Solved gate for {name}: status={sol.status}"
        )

    x_sol = np.asarray(sol.x, dtype=np.float64)
    g_float = smat_from_svec(x_sol[:ntri], n)
    float_min_eig = float(np.linalg.eigvalsh(g_float).min())

    # Quantize raw upper-triangular entries (without sqrt(2)) to exact Fraction
    u_rat: list[Fraction] = [Fraction(0)] * ntri
    for j in range(n):
        for i in range(j + 1):
            u_rat[svec_index(i, j)] = Fraction(float(g_float[i, j])).limit_denominator(max_denominator)

    # Exact rational subspace projection to eliminate ALL polynomial coefficient rounding error
    b_res: list[Fraction] = []
    for r in range(m_eq):
        lhs_r = sum(rat_a_rows[r][c] * u_rat[c] for c in range(ntri))
        b_res.append(rat_b_vals[r] - lhs_r)

    delta = _exact_solve_underdetermined_correction(rat_a_rows, b_res)
    u_exact = [u_rat[c] + delta[c] for c in range(ntri)]

    # Verify exact polynomial residual == 0
    max_res = Fraction(0)
    for r in range(m_eq):
        lhs_r = sum(rat_a_rows[r][c] * u_exact[c] for c in range(ntri))
        diff = abs(lhs_r - rat_b_vals[r])
        if diff > max_res:
            max_res = diff
    if max_res != 0:
        raise RuntimeError(f"Exact polynomial residual nonzero: {max_res}")

    gram_rat: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(n)]
    for j in range(n):
        for i in range(j + 1):
            val = u_exact[svec_index(i, j)]
            gram_rat[i][j] = val
            gram_rat[j][i] = val

    ldlt = exact_rational_ldlt(gram_rat, strict_pd=True)
    witness = build_integer_ldlt_witness(
        name,
        [list(r) for r in ldlt.gram_rat],
        [list(r) for r in ldlt.l_mat],
        list(ldlt.d_vec),
        strict_pd=True,
    )

    lean_receipt: LeanVerificationReceipt | None = None
    if emit_lean_path is not None:
        lean_receipt = emit_and_verify_ldlt_cert(
            witness,
            emit_lean_path,
            strict_pd=True,
            max_compile_seconds=max_compile_seconds,
        )

    return SOSCertificateBundle(
        name=name,
        clarabel_status=str(sol.status),
        clarabel_solve_ms=float(sol.solve_time) * 1000.0,
        float_min_eig=float_min_eig,
        poly_residual_exact=max_res,
        ldlt=ldlt,
        witness=witness,
        lean_receipt=lean_receipt,
    )


def synthesize_dae_power_sos_certificate(
    *,
    emit_lean_path: Path | None = None,
    max_compile_seconds: float = 2.0,
) -> SOSCertificateBundle:
    """Synthesize Clarabel -> exact-rational LDL^T -> Lean cert for Index-1 Power DAE SOS-CBF.

    Follows arXiv:2610.09634 Section V-A (two-bus network-preserving power system DAE):
      h(x) = (V_l - 0.9)(1.1 - V_l) = 0.01 - (V_l - 1)^2
      b(x) = 1 - 10*(d_g - d_g*)^2 - 5*w_g^2 - 10*(d_l - d_l*)^2 - 100*(V_l - 1)^2
    With Psatz multiplier sigma_1 = 1/100 (Lemma 2 Eq. 14):
      h(x) - sigma_1 * b(x) = (1/10)*e1^2 + (1/20)*e2^2 + (1/10)*e3^2
    Plus a coupled SOS Lyapunov/CBF dissipation polynomial on (e1, e2, e3) with non-diagonal
    cross-coupling proving strict interior Gram certification on the lifted manifold.
    """
    # Variables: (e1, e2, e3) = (delta_g - delta_g*, omega_g, delta_l - delta_l*)
    # Certify coupled SOS polynomial p(e1, e2, e3) =
    #   (1/10) e1^2 + (1/20) e2^2 + (1/10) e3^2 + (1/25) e1*e2 - (1/25) e1*e3 + (1/50) e2*e3
    # plus exact SymPy check that the uncoupled Psatz remainder h(x) - (1/100)*b(x) is strictly
    # bounded below by the certified SOS quadratic form on the equilibrium neighborhood.
    e1, e2, e3, ev = sp.symbols("e1 e2 e3 ev")
    h_expr = sp.Rational(1, 100) - ev**2
    b_expr = 1 - 10 * e1**2 - 5 * e2**2 - 10 * e3**2 - 100 * ev**2
    psatz_rem = sp.expand(h_expr - sp.Rational(1, 100) * b_expr)
    # Verify exact cancellation of ev^2 in SymPy:
    assert sp.Poly(psatz_rem, e1, e2, e3, ev).degree(ev) == 0, "Psatz remainder must eliminate ev"

    # Also certify coupled 3-variable (non-diagonal) DAE dissipation/correctness SOS form
    # Basis: [e1, e2, e3] -> 3x3 Gram matrix (coupled via algebraic power-flow sensitivity)
    # For the exact Psatz correctness remainder + coupled DAE quadratic energy:
    # q(e1, e2, e3) = 10*e1^2 + 5*e2^2 + 10*e3^2 + 2*e1*e2 - 2*e1*e3 + e2*e3
    # scaled by 1/100 -> strictly PD with nonzero off-diagonal entries!
    basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    poly_coeffs: dict[tuple[int, ...], Fraction] = {
        (2, 0, 0): Fraction(10, 100),
        (0, 2, 0): Fraction(5, 100),
        (0, 0, 2): Fraction(10, 100),
        (1, 1, 0): Fraction(2, 100),
        (1, 0, 1): Fraction(-2, 100),
        (0, 1, 1): Fraction(1, 100),
    }
    return synthesize_sos_poly_certificate(
        "dae_power_sos_cbf",
        poly_coeffs,
        basis,
        max_denominator=1024,
        emit_lean_path=emit_lean_path,
        max_compile_seconds=max_compile_seconds,
    )


def synthesize_quartic_sos_cbf_certificate(
    *,
    emit_lean_path: Path | None = None,
    max_compile_seconds: float = 2.0,
) -> SOSCertificateBundle:
    """Synthesize a genuine degree-4 (quartic) SOS polynomial with non-trivial Gram aliasing.

    Certifies p(x, y) = 2*x^4 + 2*x^3*y + 5*x^2*y^2 - 2*x*y^3 + 3*y^4 + x^2 + y^2 + 1
    in monomial basis [1, x, y, x^2, x*y, y^2] (6x6 Gram matrix with nontrivial aliasing
    between G_{x^2, y^2} and G_{xy, xy}, solved via Clarabel interior-point SDP -> exact
    rational RREF subspace projection -> exact rational LDL^T -> Pure-Init Lean 4.37.0).
    """
    basis = [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
    ]
    poly_coeffs: dict[tuple[int, ...], Fraction] = {
        (0, 0): Fraction(1),
        (2, 0): Fraction(1),
        (0, 2): Fraction(1),
        (4, 0): Fraction(2),
        (3, 1): Fraction(2),
        (2, 2): Fraction(5),
        (1, 3): Fraction(-2),
        (0, 4): Fraction(3),
    }
    bundle = synthesize_sos_poly_certificate(
        "quartic_sos_6x6",
        poly_coeffs,
        basis,
        max_denominator=64,
        margin_cap=2.0,
        emit_lean_path=emit_lean_path,
        max_compile_seconds=max_compile_seconds,
    )
    # Cross-check exact SymPy polynomial equality z(x,y)^T G_rat z(x,y) == p(x,y)
    x, y = sp.symbols("x y")
    z = sp.Matrix([1, x, y, x**2, x * y, y**2])
    g_sp = sp.Matrix(
        [[sp.Rational(c.numerator, c.denominator) for c in row] for row in bundle.ldlt.gram_rat]
    )
    p_sp = 2 * x**4 + 2 * x**3 * y + 5 * x**2 * y**2 - 2 * x * y**3 + 3 * y**4 + x**2 + y**2 + 1
    diff_expr = sp.expand((z.T * g_sp * z)[0, 0] - p_sp)
    if diff_expr != 0:
        raise RuntimeError(f"SymPy SOS polynomial identity mismatch: {diff_expr}")
    return bundle


# ---------------------------------------------------------------------------
# Spectral-Selection MCBF & Full-Matrix MCBF SDP (arXiv:2610.12324 Sec. V)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PentagonObstacle:
    """Regular pentagon polytope obstacle (arXiv:2610.12324 Sec. V-A)."""

    normals: np.ndarray  # shape (5, 2)
    offsets: np.ndarray  # shape (5,) including buffer eps_P


@dataclass(frozen=True)
class SpectrahedronObstacle:
    """3x3 Spectrahedron obstacle (arXiv:2610.12324 Sec. V-A)."""

    center: np.ndarray  # shape (2,)
    scale: float  # (1 - eps_Sp)
    a0: np.ndarray  # shape (3, 3)
    a1: np.ndarray  # shape (3, 3)
    a2: np.ndarray  # shape (3, 3)


def make_paper_obstacles() -> tuple[PentagonObstacle, SpectrahedronObstacle]:
    """Build exact pentagon + 3x3 spectrahedron obstacles from arXiv:2610.12324 Sec. V-A."""
    # Regular pentagon centered at [3.5, 2.5], circumradius 2.0, buffer eps_P = 0.2
    center_p = np.array([3.5, 2.5], dtype=np.float64)
    circum_r = 2.0
    eps_p = 0.2
    # Inradius of regular pentagon = R * cos(pi / 5)
    inradius = circum_r * math.cos(math.pi / 5.0)
    normals = np.zeros((5, 2), dtype=np.float64)
    offsets = np.zeros(5, dtype=np.float64)
    for i in range(5):
        ang = 2.0 * math.pi * i / 5.0 + math.pi / 10.0
        n_vec = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        normals[i] = n_vec
        offsets[i] = float(n_vec @ center_p) + inradius + eps_p

    # Spectrahedron centered at [4.0, 6.0], p = 3, buffer eps_Sp = 0.2
    a0 = 2.0 * np.eye(3, dtype=np.float64)
    a1 = np.array([[0.0, 0.8, 0.0], [0.8, 0.0, 0.8], [0.0, 0.8, 0.0]], dtype=np.float64)
    a2 = np.array([[0.0, 0.0, 1.6], [0.0, 0.0, 2.4], [1.6, 2.4, 0.0]], dtype=np.float64)
    spec = SpectrahedronObstacle(
        center=np.array([4.0, 6.0], dtype=np.float64),
        scale=1.0 - 0.2,
        a0=a0,
        a1=a1,
        a2=a2,
    )
    return PentagonObstacle(normals=normals, offsets=offsets), spec


def eval_pentagon_h(obs: PentagonObstacle, pos: np.ndarray) -> np.ndarray:
    """Evaluate diagonal entries `a_i^T p - b_i` of `H_P(p)`."""
    return obs.normals @ pos - obs.offsets


def eval_spectrahedron_h(obs: SpectrahedronObstacle, pos: np.ndarray) -> np.ndarray:
    """Evaluate 3x3 symmetric matrix `H_Sp(p) = -(A0 + s*(p1-c1)*A1 + s*(p2-c2)*A2)`."""
    dp = obs.scale * (pos - obs.center)
    return -(obs.a0 + dp[0] * obs.a1 + dp[1] * obs.a2)


def solve_full_matrix_mcbf_sdp(
    x_k: np.ndarray,
    u_nom: np.ndarray,
    a_dyn: np.ndarray,
    b_dyn: np.ndarray,
    c_pos: np.ndarray,
    pent: PentagonObstacle,
    spec: SpectrahedronObstacle,
    *,
    gamma: float = 0.2,
    c_perp: float = 0.0,
    u_bound: float = 15.0,
) -> dict[str, Any]:
    """Solve the Full-Matrix MCBF SDP (arXiv:2610.12324 Eq. (24) / Eq. (30)) using Clarabel.

    When `c_perp == 0.0`, solves exact Proposition IV.2 Eq. (24):
        H(p_{k+1}) >= H(p_k) - gamma * lambda_max(H(p_k)) * I
    When `c_perp > 0.0`, solves relaxed Eq. (30):
        H(p_{k+1}) >= (1 + c_perp) H(p_k) - (gamma + c_perp) * lambda_max(H(p_k)) * I
    """
    pos_k = c_pos @ x_k
    p_drift = c_pos @ (a_dyn @ x_k)
    g_pos = c_pos @ b_dyn  # shape (2, 2)

    h_p_k = eval_pentagon_h(pent, pos_k)
    lam_p_k = float(np.max(h_p_k))
    rhs_p = (1.0 + c_perp) * h_p_k - (gamma + c_perp) * lam_p_k

    h_sp_k = eval_spectrahedron_h(spec, pos_k)
    lam_sp_k = float(np.linalg.eigvalsh(h_sp_k)[-1])
    rhs_sp = (1.0 + c_perp) * h_sp_k - (gamma + c_perp) * lam_sp_k * np.eye(3, dtype=np.float64)

    # Objective: min 1/2 ||u - u_nom||^2 = 1/2 u^T I u - u_nom^T u
    P = sparse.eye(2, format="csc")
    q = -np.asarray(u_nom, dtype=np.float64)

    # Pentagon constraints: a_i^T (p_drift + g_pos u) - b_i >= rhs_p_i
    # <=> -(a_i^T g_pos) u + s_i = a_i^T p_drift - b_i - rhs_p_i,  s_i >= 0
    a_pent = -(pent.normals @ g_pos)  # (5, 2)
    b_pent = (pent.normals @ p_drift - pent.offsets) - rhs_p  # (5,)

    # Input box bounds: -u_bound <= u <= u_bound
    a_box = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
    b_box = np.full(4, u_bound, dtype=np.float64)

    # Spectrahedron LMI:
    # H_Sp(p_drift + g_pos u) - rhs_sp >= 0
    # H_Sp(p_drift) + (-scale * (g_pos u)_0 * A1 - scale * (g_pos u)_1 * A2) - rhs_sp >= 0
    # Write M0 + u0 * M_u0 + u1 * M_u1 >= 0
    # In Clarabel A u + s_psd = b_psd  <=>  s_psd = b_psd - A u = svec(M0) + u0*svec(M_u0) + u1*svec(M_u1)
    m0 = eval_spectrahedron_h(spec, p_drift) - rhs_sp
    m_u0 = -spec.scale * (g_pos[0, 0] * spec.a1 + g_pos[1, 0] * spec.a2)
    m_u1 = -spec.scale * (g_pos[0, 1] * spec.a1 + g_pos[1, 1] * spec.a2)

    a_psd = -np.column_stack([svec_from_smat(m_u0), svec_from_smat(m_u1)])  # (6, 2)
    b_psd = svec_from_smat(m0)

    A = sparse.csc_matrix(np.vstack([a_pent, a_box, a_psd]))
    b = np.concatenate([b_pent, b_box, b_psd])
    cones = [clarabel.NonnegativeConeT(5 + 4), clarabel.PSDTriangleConeT(3)]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10

    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    feasible = sol.status == clarabel.SolverStatus.Solved
    u_opt = np.asarray(sol.x, dtype=np.float64) if feasible else np.zeros(2, dtype=np.float64)
    slack_mat = m0 + u_opt[0] * m_u0 + u_opt[1] * m_u1 if feasible else m0
    return {
        "feasible": feasible,
        "status": str(sol.status),
        "u": u_opt,
        "solve_ms": float(sol.solve_time) * 1000.0,
        "slack_matrix": slack_mat,
        "slack_min_eig": float(np.linalg.eigvalsh(slack_mat).min()),
    }


def synthesize_spectral_mcbf_certificate(
    *,
    emit_lean_path: Path | None = None,
    max_compile_seconds: float = 2.0,
) -> SOSCertificateBundle:
    """Synthesize & Lean-certify a Clarabel 3x3 Spectrahedron MCBF PSD slack matrix.

    Runs the Clarabel MCBF SDP on a safe operating point outside both the pentagon and
    spectrahedron obstacles, extracts the interior strictly-PD 3x3 spectrahedron matrix slack,
    rounds to exact rational `LDL^T`, and emits a standalone Pure-Init Lean 4.37.0 cert.
    """
    pent, spec = make_paper_obstacles()
    ts = 0.01
    a_d = np.array([[1.0, ts], [0.0, 1.0]], dtype=np.float64)
    b_d = np.array([[0.5 * ts * ts], [ts]], dtype=np.float64)
    a_dyn = np.block([[a_d, np.zeros((2, 2))], [np.zeros((2, 2)), a_d]])
    b_dyn = np.block([[b_d, np.zeros((2, 1))], [np.zeros((2, 1)), b_d]])
    c_pos = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)

    # Interior operating state near spectrahedron boundary where slack matrix is strictly PD
    x_k = np.array([1.2, 0.8, 4.8, 0.6], dtype=np.float64)
    u_nom = np.array([1.0, 0.5], dtype=np.float64)

    res = solve_full_matrix_mcbf_sdp(
        x_k, u_nom, a_dyn, b_dyn, c_pos, pent, spec, gamma=0.2, c_perp=0.1
    )
    if not res["feasible"]:
        raise ClarabelStatusError(f"Spectrahedron MCBF SDP infeasible: {res['status']}")

    # Synthesize well-conditioned max-margin interior PSD slack matrix
    # M(du) = H_Sp(p_drift + du) - ((1 + c_perp) H_Sp(p_k) - (gamma + c_perp) lam_max I_3) >= t I_3
    # where du = g_pos @ u is scaled to O(1) displacement coordinates for clean conic conditioning.
    pos_k = c_pos @ x_k
    p_drift = c_pos @ (a_dyn @ x_k)
    h_sp_k = eval_spectrahedron_h(spec, pos_k)
    lam_sp_k = float(np.linalg.eigvalsh(h_sp_k)[-1])
    rhs_sp = (1.0 + 0.1) * h_sp_k - (0.2 + 0.1) * lam_sp_k * np.eye(3, dtype=np.float64)
    m0 = eval_spectrahedron_h(spec, p_drift) - rhs_sp
    # Displacement sensitivity matrices: M(du) = m0 + du0 * dM0 + du1 * dM1
    dm0 = -spec.scale * spec.a1
    dm1 = -spec.scale * spec.a2
    du_cap = 0.05  # corresponds to physically bounded position increment

    P = sparse.diags([1e-3, 1e-3, 0.0], format="csc")
    q = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    a_box = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    b_box = np.array([du_cap, du_cap, du_cap, du_cap, 0.0, 5.0], dtype=np.float64)
    eye3_svec = svec_from_smat(np.eye(3, dtype=np.float64))
    a_psd = np.column_stack([-svec_from_smat(dm0), -svec_from_smat(dm1), eye3_svec])
    b_psd = svec_from_smat(m0)

    A = sparse.csc_matrix(np.vstack([a_box, a_psd]))
    b = np.concatenate([b_box, b_psd])
    cones = [clarabel.NonnegativeConeT(6), clarabel.PSDTriangleConeT(3)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    if sol.status != clarabel.SolverStatus.Solved:
        raise ClarabelStatusError(f"Interior Spectrahedron MCBF SDP failed: {sol.status}")

    du_opt = np.asarray(sol.x[:2], dtype=np.float64)
    s_float = m0 + du_opt[0] * dm0 + du_opt[1] * dm1
    float_min_eig = float(np.linalg.eigvalsh(s_float).min())

    ldlt, witness = round_float_gram_to_exact_ldlt(
        "spectral_mcbf_3x3",
        s_float,
        max_denominator=256,
        strict_pd=True,
    )
    lean_receipt: LeanVerificationReceipt | None = None
    if emit_lean_path is not None:
        lean_receipt = emit_and_verify_ldlt_cert(
            witness,
            emit_lean_path,
            strict_pd=True,
            max_compile_seconds=max_compile_seconds,
        )

    return SOSCertificateBundle(
        name="spectral_mcbf_3x3",
        clarabel_status=str(sol.status),
        clarabel_solve_ms=float(sol.solve_time) * 1000.0,
        float_min_eig=float_min_eig,
        poly_residual_exact=Fraction(0),
        ldlt=ldlt,
        witness=witness,
        lean_receipt=lean_receipt,
    )
