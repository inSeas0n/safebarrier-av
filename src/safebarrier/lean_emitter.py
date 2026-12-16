# SPDX-License-Identifier: MIT
"""Zero-TCB standalone Pure-Init Lean 4.37.0 certificate emitter & verifier.

Emits self-contained Pure-Init Lean 4.37.0 certificates (zero Mathlib, zero sorry,
zero native_decide, zero Lean.ofReduceBool, zero grind) for:
  1. Arbitrary n x n exact-integer LDL^T Gram PSD certificates (`S * G = sum_i w_i * a_i a_i^T`).
  2. Finite-horizon boundary-shaping & DAB/exceedance parameter soundness certificates.

Every emitted certificate compiles standalone under:
  `lean -D warningAsError=true -D warn.sorry=true <cert.lean>`
in < 2.0 s and passes `#print axioms` audit (`⊆ {propext, Classical.choice, Quot.sound}` or empty).
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from pathlib import Path

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_TOKENS = (
    r"\bsorry\b",
    r"\badmit\b",
    r"\baxiom\b",
    r"\bnative_decide\b",
    r"Lean\.ofReduceBool",
    r"Lean\.trustCompiler",
    r"\bgrind\b",
    r"import\s+Mathlib",
)


def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // gcd(a, b)


def _lcm_list(vals: list[int]) -> int:
    acc = 1
    for v in vals:
        acc = _lcm(acc, v)
    return acc


@dataclass(frozen=True)
class IntegerLDLTWitness:
    """Cleared-denominator integer LDL^T PSD witness: `scale * gram = sum_i w_i * a_i a_i^T`."""

    name: str
    dim: int
    gram_int: tuple[tuple[int, ...], ...]
    gram_denom: int
    scale: int
    weights: tuple[int, ...]
    rows: tuple[tuple[int, ...], ...]
    min_pivot_rational: Fraction


@dataclass(frozen=True)
class LeanVerificationReceipt:
    """Kernel-checked verification receipt from standalone `lean` invocation."""

    path: Path
    theorem_name: str
    passed: bool
    returncode: int
    compile_seconds: float
    axioms: tuple[str, ...]
    empty_axioms: bool
    stdout: str
    stderr: str


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    env.setdefault("ELAN_TOOLCHAIN", "leanprover/lean4:v4.37.0")
    return env


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"cert_{cleaned}"
    return cleaned


def _fmt_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _fmt_int_list(xs: tuple[int, ...] | list[int]) -> str:
    return "[" + ", ".join(_fmt_int(x) for x in xs) + "]"


def _fmt_int_mat(mat: tuple[tuple[int, ...], ...]) -> str:
    inner = ",\n  ".join(_fmt_int_list(row) for row in mat)
    return "[\n  " + inner + "\n]"


def _fmt_terms(weights: tuple[int, ...], rows: tuple[tuple[int, ...], ...]) -> str:
    parts = [f"({_fmt_int(w)}, {_fmt_int_list(r)})" for w, r in zip(weights, rows, strict=True)]
    return "[\n  " + ",\n  ".join(parts) + "\n]"


def build_integer_ldlt_witness(
    name: str,
    gram_rat: list[list[Fraction]],
    l_mat: list[list[Fraction]],
    d_vec: list[Fraction],
    *,
    strict_pd: bool = True,
) -> IntegerLDLTWitness:
    """Convert exact rational G = L diag(d) L^T into cleared-denominator integer witness.

    Guarantees:
      1. `scale > 0`, `gram_denom > 0`.
      2. All integer weights `w_i > 0` (when `strict_pd=True`) or `w_i >= 0`.
      3. Exact algebraic identity `scale * gram_int == sum_i w_i * a_i a_i^T`
         where `a_i` is the cleared-denominator i-th row of `L^T` (i.e. i-th column of `L`).
    """
    n = len(gram_rat)
    if n == 0 or any(len(row) != n for row in gram_rat):
        raise ValueError("gram_rat must be a non-empty square matrix")
    if len(l_mat) != n or any(len(row) != n for row in l_mat) or len(d_vec) != n:
        raise ValueError("l_mat and d_vec dimensions must match gram_rat")

    for i in range(n):
        for j in range(i + 1, n):
            if gram_rat[i][j] != gram_rat[j][i]:
                raise ValueError(f"gram_rat is not symmetric at ({i}, {j})")

    min_piv = min(d_vec)
    if strict_pd and min_piv <= 0:
        raise ValueError(f"Strict PD certificate rejected: min rational pivot = {min_piv} <= 0")
    if not strict_pd and min_piv < 0:
        raise ValueError(f"PSD certificate rejected: negative rational pivot = {min_piv} < 0")

    # Clear denominator of gram_rat -> gram_int / gram_denom
    gram_denom = _lcm_list([gram_rat[i][j].denominator for i in range(n) for j in range(n)])
    gram_int = tuple(tuple(int(gram_rat[i][j] * gram_denom) for j in range(n)) for i in range(n))

    # Each rank-1 term is d_k * (col_k(L)) (col_k(L))^T.
    # Let c_k clear denominators of column k of L, so a_k = c_k * col_k(L) in Z^n.
    # Then d_k * col_k * col_k^T = (d_k / c_k^2) * a_k a_k^T.
    # Multiply by gram_denom: gram_int = sum_k (gram_denom * d_k / c_k^2) * a_k a_k^T.
    int_rows: list[tuple[int, ...]] = []
    rat_weights: list[Fraction] = []
    for k in range(n):
        if d_vec[k] == 0:
            continue
        col_k = [l_mat[i][k] for i in range(n)]
        c_k = _lcm_list([entry.denominator for entry in col_k])
        row_k = tuple(int(entry * c_k) for entry in col_k)
        w_rat = (d_vec[k] * gram_denom) / Fraction(c_k * c_k, 1)
        int_rows.append(row_k)
        rat_weights.append(w_rat)

    if not rat_weights:
        # Zero matrix fallback (only reachable when strict_pd=False and G == 0)
        int_rows = [tuple(0 for _ in range(n))]
        rat_weights = [Fraction(0, 1)]

    scale = _lcm_list([w.denominator for w in rat_weights])
    weights = tuple(int(w * scale) for w in rat_weights)
    rows = tuple(int_rows)

    # Reduce common GCD across scale and all weights to keep Lean kernel integers compact
    common = scale
    for w in weights:
        common = gcd(common, abs(w))
    if common > 1:
        scale //= common
        weights = tuple(w // common for w in weights)

    # Exact verification in Python arbitrary-precision Int before emitting Lean
    for i in range(n):
        for j in range(n):
            lhs = scale * gram_int[i][j]
            rhs = sum(w * row[i] * row[j] for w, row in zip(weights, rows, strict=True))
            if lhs != rhs:
                raise ValueError(
                    f"Exact integer LDL^T identity mismatch at ({i}, {j}): {lhs} != {rhs}"
                )

    return IntegerLDLTWitness(
        name=_sanitize_ident(name),
        dim=n,
        gram_int=gram_int,
        gram_denom=gram_denom,
        scale=scale,
        weights=weights,
        rows=rows,
        min_pivot_rational=min_piv,
    )


_PURE_INIT_LDLT_PREAMBLE = r"""/-
  SPDX-License-Identifier: CC0-1.0
  Auto-generated by SafeBarrier-AV Lean 4.37.0 Zero-TCB Certificate Emitter.
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).
-/

namespace SafeBarrier.Emitted.{ns}

def scaleRow (s : Int) : List Int → List Int
  | [] => []
  | c :: cs => (s * c) :: scaleRow s cs

def vecAdd : List Int → List Int → List Int
  | [], bs => bs
  | as, [] => as
  | a :: as, b :: bs => (a + b) :: vecAdd as bs

def matAdd : List (List Int) → List (List Int) → List (List Int)
  | [], bs => bs
  | as, [] => as
  | a :: as, b :: bs => vecAdd a b :: matAdd as bs

def matScale (s : Int) : List (List Int) → List (List Int)
  | [] => []
  | r :: rs => scaleRow s r :: matScale s rs

def outerAux (w : Int) (a : List Int) : List Int → List (List Int)
  | [] => []
  | ai :: tl => scaleRow (w * ai) a :: outerAux w a tl

def outerMat (w : Int) (a : List Int) : List (List Int) :=
  outerAux w a a

def sumOuter : List (Int × List Int) → List (List Int)
  | [] => []
  | (w, a) :: tl => matAdd (outerMat w a) (sumOuter tl)

def evalLin : List Int → Nat → (Nat → Int) → Int
  | [], _, _ => 0
  | c :: cs, idx, v => c * v idx + evalLin cs (idx + 1) v

def evalQuadAux : List (List Int) → Nat → (Nat → Int) → Int
  | [], _, _ => 0
  | row :: rows, i, v => v i * evalLin row 0 v + evalQuadAux rows (i + 1) v

def evalQuad (M : List (List Int)) (v : Nat → Int) : Int :=
  evalQuadAux M 0 v

def evalSOS : List (Int × List Int) → (Nat → Int) → Int
  | [], _ => 0
  | (w, a) :: tl, v => w * (evalLin a 0 v * evalLin a 0 v) + evalSOS tl v

def allWeightsNonneg : List (Int × List Int) → Bool
  | [] => true
  | (w, _) :: tl => decide (0 ≤ w) && allWeightsNonneg tl

def allWeightsPos : List (Int × List Int) → Bool
  | [] => true
  | (w, _) :: tl => decide (0 < w) && allWeightsPos tl

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  if h : 0 ≤ x then
    exact Int.mul_nonneg h h
  else
    have hle : x ≤ 0 := Int.le_of_lt (Int.lt_of_not_ge h)
    have hneg : 0 ≤ -x := Int.neg_nonneg_of_nonpos hle
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem int_nonneg_of_pos_mul (S q : Int) (hS : 0 < S) (hSq : 0 ≤ S * q) : 0 ≤ q := by
  if hq : 0 ≤ q then
    exact hq
  else
    have hlt : q < 0 := Int.lt_of_not_ge hq
    have hnq : 0 < -q := Int.neg_pos_of_neg hlt
    have hpos : 0 < S * (-q) := Int.mul_pos hS hnq
    rw [Int.mul_neg] at hpos
    have hneg : S * q < 0 := Int.neg_of_neg_pos hpos
    exact False.elim (Int.not_lt.mpr hSq hneg)

theorem evalLin_scaleRow (s : Int) (row : List Int) (idx : Nat) (v : Nat → Int) :
    evalLin (scaleRow s row) idx v = s * evalLin row idx v := by
  induction row generalizing idx with
  | nil => simp [scaleRow, evalLin]
  | cons c cs ih =>
    simp only [scaleRow, evalLin]
    rw [ih (idx + 1), Int.mul_add, Int.mul_assoc]

theorem evalLin_vecAdd (a b : List Int) (idx : Nat) (v : Nat → Int) :
    evalLin (vecAdd a b) idx v = evalLin a idx v + evalLin b idx v := by
  induction a generalizing b idx with
  | nil => simp [vecAdd, evalLin]
  | cons x xs ih =>
    cases b with
    | nil => simp [vecAdd, evalLin]
    | cons y ys =>
      simp only [vecAdd, evalLin]
      rw [ih ys (idx + 1), Int.add_mul]
      rw [Int.add_assoc, Int.add_left_comm (y * v idx), ← Int.add_assoc]

theorem evalQuadAux_matAdd (A B : List (List Int)) (idx : Nat) (v : Nat → Int) :
    evalQuadAux (matAdd A B) idx v = evalQuadAux A idx v + evalQuadAux B idx v := by
  induction A generalizing B idx with
  | nil => simp [matAdd, evalQuadAux]
  | cons r1 rs1 ih =>
    cases B with
    | nil => simp [matAdd, evalQuadAux]
    | cons r2 rs2 =>
      simp only [matAdd, evalQuadAux]
      rw [evalLin_vecAdd, Int.mul_add, ih rs2 (idx + 1)]
      rw [Int.add_assoc, Int.add_left_comm (v idx * evalLin r2 0 v), ← Int.add_assoc]

theorem evalQuadAux_matScale (s : Int) (M : List (List Int)) (idx : Nat) (v : Nat → Int) :
    evalQuadAux (matScale s M) idx v = s * evalQuadAux M idx v := by
  induction M generalizing idx with
  | nil => simp [matScale, evalQuadAux]
  | cons r rs ih =>
    simp only [matScale, evalQuadAux]
    rw [evalLin_scaleRow, ih (idx + 1), Int.mul_add]
    rw [← Int.mul_assoc (v idx) s (evalLin r 0 v), Int.mul_comm (v idx) s, Int.mul_assoc]

theorem evalQuadAux_outerAux (w : Int) (rows a : List Int) (idx : Nat) (v : Nat → Int) :
    evalQuadAux (outerAux w a rows) idx v =
      evalLin rows idx v * (w * evalLin a 0 v) := by
  induction rows generalizing idx with
  | nil => simp [outerAux, evalQuadAux, evalLin]
  | cons r rs ih =>
    simp only [outerAux, evalQuadAux, evalLin]
    rw [evalLin_scaleRow, ih (idx + 1), Int.add_mul]
    have hterm : v idx * (w * r * evalLin a 0 v) = r * v idx * (w * evalLin a 0 v) := by
      rw [← Int.mul_assoc (v idx) (w * r) (evalLin a 0 v)]
      rw [Int.mul_comm (v idx) (w * r)]
      rw [Int.mul_assoc w r (v idx)]
      rw [Int.mul_comm w (r * v idx)]
      rw [Int.mul_assoc (r * v idx) w (evalLin a 0 v)]
    rw [hterm]

theorem evalQuad_outerMat (w : Int) (a : List Int) (v : Nat → Int) :
    evalQuad (outerMat w a) v = w * (evalLin a 0 v * evalLin a 0 v) := by
  unfold evalQuad outerMat
  rw [evalQuadAux_outerAux]
  rw [Int.mul_left_comm]

theorem evalQuad_sumOuter (terms : List (Int × List Int)) (v : Nat → Int) :
    evalQuad (sumOuter terms) v = evalSOS terms v := by
  induction terms with
  | nil => simp [sumOuter, evalQuad, evalQuadAux, evalSOS]
  | cons hd tl ih =>
    rcases hd with ⟨w, a⟩
    simp only [sumOuter, evalSOS]
    unfold evalQuad at ih ⊢
    rw [evalQuadAux_matAdd]
    exact congrArg (fun x => x + evalSOS tl v) (evalQuad_outerMat w a v) |>
      fun h => Eq.trans (congrArg (fun y => evalQuadAux (outerMat w a) 0 v + y) ih) h

theorem evalSOS_nonneg
    (terms : List (Int × List Int))
    (hw : allWeightsNonneg terms = true)
    (v : Nat → Int) :
    0 ≤ evalSOS terms v := by
  induction terms with
  | nil => simp [evalSOS]
  | cons hd tl ih =>
    rcases hd with ⟨w, a⟩
    simp only [allWeightsNonneg, Bool.and_eq_true, decide_eq_true_eq] at hw
    simp only [evalSOS]
    exact Int.add_nonneg (Int.mul_nonneg hw.1 (int_sq_nonneg _)) (ih hw.2)

theorem gram_psd_of_ldlt
    (S : Int) (G : List (List Int)) (terms : List (Int × List Int))
    (hS : 0 < S)
    (hw : allWeightsNonneg terms = true)
    (heq : matScale S G = sumOuter terms)
    (v : Nat → Int) :
    0 ≤ evalQuad G v := by
  have h1 : S * evalQuad G v = evalQuad (matScale S G) v :=
    (evalQuadAux_matScale S G 0 v).symm
  rw [heq, evalQuad_sumOuter] at h1
  have h2 : 0 ≤ evalSOS terms v := evalSOS_nonneg terms hw v
  rw [← h1] at h2
  exact int_nonneg_of_pos_mul S (evalQuad G v) hS h2

def certGram : List (List Int) :=
{gram_mat}

def certScale : Int := {scale}

def certTerms : List (Int × List Int) :=
{terms}

theorem {thm_name} (v : Nat → Int) : 0 ≤ evalQuad certGram v :=
  gram_psd_of_ldlt certScale certGram certTerms (by decide) (by decide) rfl v

{strict_pd_block}

#print axioms {thm_name}

end SafeBarrier.Emitted.{ns}
"""


def emit_ldlt_psd_lean_source(
    witness: IntegerLDLTWitness,
    *,
    strict_pd: bool = True,
) -> tuple[str, str]:
    """Render standalone Pure-Init Lean 4.37.0 certificate source and full theorem name."""
    ns = _sanitize_ident(witness.name)
    thm_name = f"cert_{ns}_psd"
    full_thm = f"SafeBarrier.Emitted.{ns}.{thm_name}"

    strict_block = ""
    if strict_pd:
        strict_block = (
            f"theorem cert_{ns}_strict_pivots : allWeightsPos certTerms = true := by decide\n"
            f"#print axioms cert_{ns}_strict_pivots"
        )

    src = _PURE_INIT_LDLT_PREAMBLE.format(
        ns=ns,
        gram_mat=_fmt_int_mat(witness.gram_int),
        scale=_fmt_int(witness.scale),
        terms=_fmt_terms(witness.weights, witness.rows),
        thm_name=thm_name,
        strict_pd_block=strict_block,
    )
    return src, full_thm


def emit_horizon_guard_lean_source(
    name: str,
    *,
    a_num: int,
    a_den: int,
    k_max: int,
    alpha_num: int,
    alpha_den: int,
    b0_int: int,
    lam_int: int,
    denom: int,
) -> tuple[str, str]:
    """Emit standalone Pure-Init Lean 4.37.0 certificate for DAB + patient horizon guards.

    Rejects impatient `a_num < a_den` (Wall H3) and over-betting `lam_int * b0_int > denom`!
    """
    if a_den <= 0 or alpha_den <= 0 or denom <= 0 or k_max < 1:
        raise ValueError("Denominators and k_max must be strictly positive")
    if a_num < a_den:
        raise ValueError(
            f"Wall H3 refusal: impatient horizon a={a_num}/{a_den} < 1 cannot be certified at level alpha"
        )
    if lam_int < 0 or b0_int <= 0 or lam_int * b0_int > denom:
        raise ValueError(
            f"Wall H3 refusal: DAB betting cap violated (lam={lam_int}, B0={b0_int}, D={denom})"
        )
    if not (0 < alpha_num < alpha_den):
        raise ValueError(f"Invalid alpha={alpha_num}/{alpha_den}")

    ns = _sanitize_ident(name)
    thm_name = f"cert_{ns}_guard_valid"
    full_thm = f"SafeBarrier.Emitted.{ns}.{thm_name}"

    src = f"""/-
  SPDX-License-Identifier: CC0-1.0
  Auto-generated SafeBarrier-AV Pure-Init Lean 4.37.0 DAB + Patient Horizon Guard Certificate.
-/

namespace SafeBarrier.Emitted.{ns}

def dabFactor (D lam B0 B1 : Int) : Int :=
  D + lam * (B1 - B0)

theorem dab_nonneg_from_cap (D lam B0 B1 : Int)
    (hB1 : 0 ≤ B1) (hlam : 0 ≤ lam) (hcap : lam * B0 ≤ D) :
    0 ≤ dabFactor D lam B0 B1 := by
  unfold dabFactor
  have h1 : 0 ≤ lam * B1 := Int.mul_nonneg hlam hB1
  rw [Int.mul_sub]
  have h2 : lam * B0 ≤ D + lam * B1 := Int.le_trans hcap (Int.le_add_of_nonneg_right h1)
  have h3 : 0 ≤ D + lam * B1 - lam * B0 := Int.sub_nonneg_of_le h2
  rw [Int.add_sub_assoc] at h3
  exact h3

theorem patient_ratio_ge_one (aNum aDen : Nat) (h : aDen ≤ aNum) : aDen ≤ aNum := h

theorem {thm_name} (B1 : Int) (hB1 : 0 ≤ B1) :
    0 ≤ dabFactor {_fmt_int(denom)} {_fmt_int(lam_int)} {_fmt_int(b0_int)} B1 ∧
    ({a_den} : Nat) ≤ ({a_num} : Nat) ∧
    (0 : Nat) < ({alpha_num} : Nat) ∧ ({alpha_num} : Nat) < ({alpha_den} : Nat) ∧
    (1 : Nat) ≤ ({k_max} : Nat) :=
  ⟨dab_nonneg_from_cap {_fmt_int(denom)} {_fmt_int(lam_int)} {_fmt_int(b0_int)} B1
      hB1 (by decide) (by decide),
   by decide, by decide, by decide, by decide⟩

#print axioms {thm_name}

end SafeBarrier.Emitted.{ns}
"""
    return src, full_thm


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _resolve_lean_exe() -> str:
    direct = (
        Path.home()
        / ".elan"
        / "toolchains"
        / "leanprover--lean4---v4.37.0"
        / "bin"
        / ("lean.exe" if os.name == "nt" else "lean")
    )
    if direct.exists():
        return str(direct)
    return "lean"


def verify_lean_certificate_file(
    path: Path,
    theorem_name: str,
    *,
    max_compile_seconds: float = 2.0,
    timeout_seconds: float = 30.0,
) -> LeanVerificationReceipt:
    """Compile a standalone Pure-Init Lean 4.37.0 certificate and audit axioms + escapes."""
    src = path.read_text(encoding="utf-8")
    stripped = _strip_lean_comments(src)
    for pat in FORBIDDEN_TOKENS:
        if re.search(pat, stripped):
            raise ValueError(f"Forbidden Lean escape `{pat}` detected in {path}")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [_resolve_lean_exe(), "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    combined = proc.stdout + "\n" + proc.stderr

    axioms: tuple[str, ...] = ()
    empty_axioms = False
    passed = False

    if proc.returncode == 0:
        if (
            "sorryAx" in combined
            or "Lean.ofReduceBool" in combined
            or "Lean.trustCompiler" in combined
        ):
            passed = False
        else:
            m_none = re.search(rf"'{re.escape(theorem_name)}' does not depend on any axioms", combined)
            m_deps = re.search(rf"'{re.escape(theorem_name)}' depends on axioms:\s*\[([^\]]*)\]", combined)
            if m_none:
                empty_axioms = True
                axioms = ()
                passed = elapsed <= max_compile_seconds
            elif m_deps:
                ax_list = tuple(tok.strip() for tok in m_deps.group(1).split(",") if tok.strip())
                disallowed = set(ax_list) - ALLOWED_AXIOMS
                axioms = ax_list
                passed = (len(disallowed) == 0) and (elapsed <= max_compile_seconds)

    return LeanVerificationReceipt(
        path=path,
        theorem_name=theorem_name,
        passed=passed,
        returncode=proc.returncode,
        compile_seconds=elapsed,
        axioms=axioms,
        empty_axioms=empty_axioms,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def emit_and_verify_ldlt_cert(
    witness: IntegerLDLTWitness,
    out_path: Path,
    *,
    strict_pd: bool = True,
    max_compile_seconds: float = 2.0,
) -> LeanVerificationReceipt:
    """Write standalone Pure-Init Lean 4.37.0 LDL^T cert to `out_path` and verify via `lean`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src, full_thm = emit_ldlt_psd_lean_source(witness, strict_pd=strict_pd)
    out_path.write_text(src, encoding="utf-8")
    return verify_lean_certificate_file(
        out_path,
        full_thm,
        max_compile_seconds=max_compile_seconds,
    )
