# SPDX-License-Identifier: MIT
"""Exact-rational & outward-rounded IEEE-754 dual anytime-valid e-process reference.

Implements the unified two-sided runtime monitor fusing:
  1. DAB + Finite-Horizon Boundary Shaping (arXiv:2610.27726, Prop. 1, Eq. 4, Thm. 4, Rmk. 2)
  2. Zero-Bonferroni Simultaneous Margin Grid & Exceedance-Risk Transfer (arXiv:2610.23746,
     Eqs. 14, 16, 18, 24-31, Thms. 1-3)

Wall H3 invariants enforced unconditionally:
  - Strictly F_t-measurable DAB betting fraction: 0 <= lambda_t <= (1 - eps_ulp) / B(x_t).
  - Strictly non-negative barrier inputs: B(x) < 0 or non-finite fails closed.
  - Horizon honesty: a >= 1 certifies level-alpha; 0 < a < 1 NEVER claims level-alpha and
    always reports the exact Theorem 4 inflated bound min(1, alpha * a^(-(K_max - 1))).
  - Outward-safe IEEE-754 rounding: evidence is rounded DOWN and thresholds/transfer risks
    are rounded UP, guaranteeing 0 false certifications vs the exact Fraction oracle.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

DBL_EPSILON = 2.220446049250313e-16  # 2^-52
EPS_ULP = 4.0 * DBL_EPSILON  # ~8.88e-16 conservative betting cap margin
# sum_{n=2}^\infty 1/(n * ln(n)^2) = 2.109742801... < 2.11 strictly
KAPPA_REPEATED_SAFE = 2.11


def round_down_ulp(x: float, ulps: int = 1) -> float:
    """Conservatively step finite float `x` downward by `ulps` IEEE-754 ULPs."""
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value in round_down_ulp: {x}")
    out = x
    for _ in range(ulps):
        out = math.nextafter(out, -math.inf)
    return out


def round_up_ulp(x: float, ulps: int = 1) -> float:
    """Conservatively step finite float `x` upward by `ulps` IEEE-754 ULPs."""
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value in round_up_ulp: {x}")
    out = x
    for _ in range(ulps):
        out = math.nextafter(out, math.inf)
    return out


def conservative_barrier_loss(h_hat: float, h_next: float) -> float:
    """Compute conservative upward-rounded barrier loss `Y_t = [h_hat - h_next]_+`."""
    if not (math.isfinite(h_hat) and math.isfinite(h_next)):
        raise ValueError(f"Non-finite barrier values: h_hat={h_hat}, h_next={h_next}")
    diff = h_hat - h_next
    if diff <= 0.0:
        return 0.0
    return round_up_ulp(diff, ulps=2)


def pairwise_sum_f64(vals: Sequence[float]) -> float:
    """Deterministic binary-tree pairwise sum matching C++ scalar/AVX2/AVX-512 reduction."""
    n = len(vals)
    if n == 0:
        return 0.0
    if n == 8:
        # Matches exact AVX-512 _mm512_extractf64x4_pd + AVX2 + SSE pairwise lane order:
        # lo=(0,1,2,3) + hi=(4,5,6,7) -> (0+4, 1+5, 2+6, 3+7)
        # -> ((0+4)+(2+6)) + ((1+5)+(3+7))
        a0 = vals[0] + vals[4]
        a1 = vals[1] + vals[5]
        a2 = vals[2] + vals[6]
        a3 = vals[3] + vals[7]
        b0 = a0 + a2
        b1 = a1 + a3
        return b0 + b1
    cur = list(vals)
    while len(cur) > 1:
        nxt: list[float] = []
        i = 0
        while i + 1 < len(cur):
            nxt.append(cur[i] + cur[i + 1])
            i += 2
        if i < len(cur):
            nxt.append(cur[i])
        cur = nxt
    return cur[0]


@dataclass(frozen=True)
class HorizonGuarantee:
    """Exact Theorem 4 (arXiv:2610.27726) false-alarm bound report."""

    alpha: float
    a: float
    k_max: int
    step: int
    regime: str  # "patient_level_alpha" | "neutral_level_alpha" | "impatient_inflated"
    level_alpha_certified: bool
    episode_bound: float
    step_bound: float
    threshold_at_step: float


def theorem4_false_alarm_bound(
    alpha: float,
    a: float,
    k_max: int,
    step: int | None = None,
    *,
    require_level_alpha: bool = False,
) -> HorizonGuarantee:
    """Compute exact Theorem 4 stepwise and whole-horizon false-alarm bounds.

    Wall H3: NEVER claims level-alpha for impatient `0 < a < 1`. Raises `ValueError` if
    `require_level_alpha=True` and `a < 1.0`.
    """
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not (math.isfinite(a) and a > 0.0):
        raise ValueError(f"patience parameter a must be > 0, got {a}")
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}")

    t = k_max if step is None else step
    if not (1 <= t <= k_max):
        raise ValueError(f"step must satisfy 1 <= t <= k_max ({k_max}), got {t}")

    rem = k_max - t
    thr = round_up_ulp((a**rem) / alpha, ulps=4)

    if a >= 1.0:
        regime = "neutral_level_alpha" if a == 1.0 else "patient_level_alpha"
        step_b = min(1.0, alpha * (a ** (-rem)))
        return HorizonGuarantee(
            alpha=alpha,
            a=a,
            k_max=k_max,
            step=t,
            regime=regime,
            level_alpha_certified=True,
            episode_bound=alpha,
            step_bound=step_b,
            threshold_at_step=thr,
        )

    if require_level_alpha:
        raise ValueError(
            f"Wall H3 violation: impatient horizon a={a} < 1 does NOT preserve level-alpha={alpha}; "
            f"exact Theorem 4 bound is min(1, alpha * a^(-(K_max-1))) = "
            f"{min(1.0, alpha * (a ** (-(k_max - 1)))):.6g}"
        )

    inflated = min(1.0, alpha * (a ** (-(k_max - 1))))
    return HorizonGuarantee(
        alpha=alpha,
        a=a,
        k_max=k_max,
        step=t,
        regime="impatient_inflated",
        level_alpha_certified=False,
        episode_bound=inflated,
        step_bound=inflated,
        threshold_at_step=thr,
    )


# ---------------------------------------------------------------------------
# 1. DAB + Finite-Horizon Drift Monitor (arXiv:2610.27726)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DABStepReceipt:
    """Observable audit record of one DAB step."""

    step: int
    b_prev: float
    b_next: float
    delta: float
    lam_used: float
    factor: float
    evidence: float
    threshold: float
    alarm: bool


class OutwardSafeDABMonitor:
    """Outward-rounded IEEE-754 DAB + a-horizon monitor (arXiv:2610.27726).

    Strictly F_t-measurable: `lam_t` is computed solely from `(S_t, Q_t, B_t)` BEFORE observing
    `B_{t+1}`. Evidence `M_t` is rounded conservatively DOWN; threshold `a^(K_max-t)/alpha` is
    rounded conservatively UP.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        k_max: int = 400,
        a: float = 1.0,
        gamma: float = 0.92,
        u_cap: float = 100.0,
        eps: float = 1e-12,
        require_level_alpha: bool = False,
        direct_mode: bool = False,
    ) -> None:
        self.guarantee = theorem4_false_alarm_bound(
            alpha, a, k_max, step=k_max, require_level_alpha=require_level_alpha
        )
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if not (math.isfinite(u_cap) and u_cap > 0.0):
            raise ValueError(f"u_cap must be finite > 0, got {u_cap}")
        if not (math.isfinite(eps) and eps > 0.0):
            raise ValueError(f"eps must be finite > 0, got {eps}")

        self.alpha = alpha
        self.k_max = k_max
        self.a = a
        self.gamma = gamma
        self.u_cap = u_cap
        self.eps = eps
        self.direct_mode = direct_mode

        self.step_count: int = 0
        self.s_mom: float = 0.0
        self.q_mom: float = 0.0
        self.evidence: float = 1.0
        self.alarmed: bool = False
        self.alarm_step: int | None = None
        self._b_curr: float | None = None

    def reset(self, b0: float) -> None:
        if not (math.isfinite(b0) and b0 >= 0.0):
            raise ValueError(f"Wall H3/ATK-10 refusal: invalid initial barrier B0={b0}")
        self.step_count = 0
        self.s_mom = 0.0
        self.q_mom = 0.0
        self.evidence = 1.0
        self.alarmed = False
        self.alarm_step = None
        self._b_curr = float(b0)

    def predict_bet(self, b_curr: float) -> float:
        """Compute strictly F_t-measurable conservative betting fraction lambda_t."""
        if not (math.isfinite(b_curr) and b_curr >= 0.0):
            raise ValueError(f"Wall H3/ATK-10 refusal: negative or non-finite B(x_t)={b_curr}")
        if b_curr <= 0.0:
            return 0.0
        # Conservative downward cap: lam <= (1 - EPS_ULP) / B_t
        cap_raw = (1.0 - EPS_ULP) / b_curr
        cap = max(0.0, round_down_ulp(cap_raw, ulps=2))
        if self.direct_mode:
            return min(self.u_cap, cap)
        lam_k = max(self.s_mom / (self.q_mom + self.eps), 0.0)
        lam = min(lam_k, self.u_cap, cap)
        lam = max(0.0, round_down_ulp(lam, ulps=1)) if lam > 0.0 else 0.0
        # Hard invariant verify: lam * b_curr <= 1.0 strictly
        if lam * b_curr > 1.0:
            lam = max(0.0, round_down_ulp(lam, ulps=4))
        return lam

    def threshold_for_step(self, t: int) -> float:
        rem = max(0, self.k_max - t)
        return round_up_ulp((self.a**rem) / self.alpha, ulps=4)

    def update(self, b_next: float) -> DABStepReceipt:
        """Consume B(x_{t+1}), update M_{t+1} using F_t-measurable lambda_t, then update moments."""
        if self._b_curr is None:
            raise RuntimeError("Must call reset(b0) before update(b_next)")
        if not (math.isfinite(b_next) and b_next >= 0.0):
            raise ValueError(f"Wall H3/ATK-10 refusal: negative or non-finite B(x_{{t+1}})={b_next}")

        b_prev = self._b_curr
        lam_t = self.predict_bet(b_prev)
        delta = b_next - b_prev

        # Outward-safe downward factor: E_{t+1} = max(0, down(1 + lam_t * delta))
        raw_factor = 1.0 + lam_t * delta
        factor = 0.0 if raw_factor <= 0.0 else max(0.0, round_down_ulp(raw_factor, ulps=2))

        prod = self.evidence * factor
        if math.isfinite(prod):
            self.evidence = 0.0 if prod <= 0.0 else max(0.0, round_down_ulp(prod, ulps=2))
        else:
            # Overflow on valid positive product: cap at large finite sentinel > any threshold
            self.evidence = 1e300

        self.step_count += 1
        thr = self.threshold_for_step(self.step_count)
        hit = self.evidence >= thr
        if hit and not self.alarmed:
            self.alarmed = True
            self.alarm_step = self.step_count

        # Update discounted moments strictly AFTER applying lam_t (no lookahead!)
        self.s_mom = self.gamma * self.s_mom + delta
        self.q_mom = self.gamma * self.q_mom + delta * delta
        self._b_curr = float(b_next)

        return DABStepReceipt(
            step=self.step_count,
            b_prev=b_prev,
            b_next=float(b_next),
            delta=delta,
            lam_used=lam_t,
            factor=factor,
            evidence=self.evidence,
            threshold=thr,
            alarm=self.alarmed,
        )


class ExactRationalDABMonitor:
    """Exact arbitrary-precision `Fraction` DAB monitor oracle (zero floating-point error)."""

    def __init__(
        self,
        *,
        alpha: Fraction = Fraction(1, 20),
        k_max: int = 400,
        a: Fraction = Fraction(1, 1),
        gamma: Fraction = Fraction(92, 100),
        u_cap: Fraction = Fraction(100, 1),
        eps: Fraction = Fraction(1, 10**12),
    ) -> None:
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        if a <= 0 or k_max < 1:
            raise ValueError("a > 0 and k_max >= 1 required")
        self.alpha = alpha
        self.k_max = k_max
        self.a = a
        self.gamma = gamma
        self.u_cap = u_cap
        self.eps = eps
        self.step_count = 0
        self.s_mom = Fraction(0)
        self.q_mom = Fraction(0)
        self.evidence = Fraction(1)
        self.alarmed = False
        self._b_curr: Fraction | None = None

    def reset(self, b0: Fraction) -> None:
        if b0 < 0:
            raise ValueError("Negative barrier B0")
        self.step_count = 0
        self.s_mom = Fraction(0)
        self.q_mom = Fraction(0)
        self.evidence = Fraction(1)
        self.alarmed = False
        self._b_curr = b0

    def update(self, b_next: Fraction, *, override_lam: Fraction | None = None) -> tuple[Fraction, bool]:
        if self._b_curr is None:
            raise RuntimeError("Call reset(b0) first")
        if b_next < 0:
            raise ValueError("Negative barrier B_next")
        b_prev = self._b_curr
        if override_lam is not None:
            lam = override_lam
            if lam < 0 or (b_prev > 0 and lam * b_prev > 1):
                raise ValueError(f"Over-betting rejected in exact oracle: lam={lam}, B={b_prev}")
        else:
            if b_prev == 0:
                lam = Fraction(0)
            else:
                lam_k = max(self.s_mom / (self.q_mom + self.eps), Fraction(0))
                lam = min(lam_k, self.u_cap, Fraction(1, 1) / b_prev)

        delta = b_next - b_prev
        factor = Fraction(1) + lam * delta
        assert factor >= 0, f"Exact DAB nonnegativity invariant violated: {factor}"
        self.evidence *= factor
        self.step_count += 1
        rem = max(0, self.k_max - self.step_count)
        thr = (self.a**rem) / self.alpha
        if self.evidence >= thr:
            self.alarmed = True
        self.s_mom = self.gamma * self.s_mom + delta
        self.q_mom = self.gamma * self.q_mom + delta * delta
        self._b_curr = b_next
        return self.evidence, self.alarmed


# ---------------------------------------------------------------------------
# 2. Zero-Bonferroni Simultaneous Margin Grid (arXiv:2610.23746)
# ---------------------------------------------------------------------------


def validate_margin_and_gain_grids(
    margins: Sequence[float],
    gains: Sequence[float],
    *,
    c_max: float,
    alpha: float,
    alpha_0: float,
    delta: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Fail-closed validation of monotone grid Gamma, admissible gains Lambda, and levels."""
    if not (math.isfinite(alpha) and math.isfinite(alpha_0) and 0.0 < alpha <= alpha_0 < 1.0):
        raise ValueError(f"Require 0 < alpha ({alpha}) <= alpha_0 ({alpha_0}) < 1")
    if not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError(f"Require 0 < delta < 1, got {delta}")
    if not (math.isfinite(c_max) and c_max > 0.0):
        raise ValueError(f"Require finite c_max > 0, got {c_max}")
    if len(margins) == 0 or len(gains) == 0:
        raise ValueError("margins and gains must be non-empty")

    m_tuple = tuple(float(c) for c in margins)
    for idx, c in enumerate(m_tuple):
        if not math.isfinite(c) or c < 0.0 or c >= c_max:
            raise ValueError(f"Margin margins[{idx}]={c} out of [0, c_max={c_max})")
        if idx > 0 and c <= m_tuple[idx - 1]:
            raise ValueError(
                f"Wall H3/ATK-04 refusal: margin grid must be strictly increasing "
                f"(margins[{idx - 1}]={m_tuple[idx - 1]} >= margins[{idx}]={c})"
            )

    lam_cap = (1.0 - EPS_ULP) / (1.0 - alpha)
    g_tuple = tuple(float(g) for g in gains)
    for idx, lam in enumerate(g_tuple):
        if not math.isfinite(lam) or lam <= 0.0 or lam > lam_cap:
            raise ValueError(
                f"Wall H3 refusal: gain gains[{idx}]={lam} outside (0, (1-eps)/(1-alpha)={lam_cap}]"
            )
    return m_tuple, g_tuple


def repeated_test_delta(delta: float, test_index_1based: int) -> float:
    """Allocate repeated-test error budget delta_r = delta / (kappa * (r+1) * ln^2(r+1))."""
    if test_index_1based < 1:
        raise ValueError("test_index_1based must be >= 1")
    n = float(test_index_1based + 1)
    ln_n = math.log(n)
    denom = KAPPA_REPEATED_SAFE * n * ln_n * ln_n
    return round_down_ulp(delta / denom, ulps=2)


@dataclass
class MarginCertificate:
    """Stored certification record `(c_idx, test_id, sigma, tau)` for transfer check."""

    margin_idx: int
    margin_value: float
    test_id: int
    sigma: int
    tau: int


@dataclass
class _ActiveGridTest:
    """Internal state for one active parallel margin-grid test."""

    test_id: int
    sigma: int
    threshold: float
    e_grid: list[list[float]]
    done: list[bool]


@dataclass(frozen=True)
class MarginGridStepResult:
    """Structured output of one margin-grid update step."""

    step: int
    mixtures: list[float]
    certified_mask: list[bool]
    num_certificates: int


class ExactRationalMarginGridMonitor:
    """Gold-standard arbitrary-precision `Fraction` zero-Bonferroni margin grid oracle.

    Used to verify `0` false certifications and `<= 1e-12` relative drift of both
    `OutwardSafeMarginGridMonitor` (Python float64) and C++20 AVX-512 `eprocess_avx512.hpp`.
    """

    def __init__(
        self,
        margins: Sequence[Fraction],
        gains: Sequence[Fraction],
        *,
        c_max: Fraction,
        alpha: Fraction,
        delta: Fraction,
    ) -> None:
        if not (0 < alpha < 1) or not (0 < delta < 1):
            raise ValueError("alpha and delta must lie in (0, 1)")
        for i, c in enumerate(margins):
            if c < 0 or c >= c_max or (i > 0 and c <= margins[i - 1]):
                raise ValueError("margins must be strictly increasing in [0, c_max)")
        lam_cap = Fraction(1, 1) / (Fraction(1, 1) - alpha)
        for lam in gains:
            if lam < 0 or lam > lam_cap:
                raise ValueError(f"gain {lam} exceeds 1/(1-alpha)={lam_cap}")

        self.margins = tuple(margins)
        self.gains = tuple(gains)
        self.c_max = c_max
        self.alpha = alpha
        self.delta = delta
        self.threshold = Fraction(1, 1) / delta
        self.m = len(self.margins)
        self.l = len(self.gains)
        self.e_grid: list[list[Fraction]] = [[Fraction(1) for _ in range(self.l)] for _ in range(self.m)]
        self.certified: list[bool] = [False] * self.m
        self.cert_times: list[int | None] = [None] * self.m
        self.step_count = 0

    def update(self, y_loss: Fraction) -> tuple[list[Fraction], list[bool]]:
        if y_loss < 0:
            raise ValueError("Barrier loss Y_t must be >= 0")
        self.step_count += 1
        mixtures: list[Fraction] = []
        for mi, c in enumerate(self.margins):
            z = Fraction(1) if y_loss > c else Fraction(0)
            row = self.e_grid[mi]
            for li, lam in enumerate(self.gains):
                fac = Fraction(1) + lam * (self.alpha - z)
                assert fac >= 0
                row[li] *= fac
            mix = sum(row, Fraction(0)) / Fraction(self.l, 1)
            mixtures.append(mix)
            if mix >= self.threshold and not self.certified[mi]:
                self.certified[mi] = True
                self.cert_times[mi] = self.step_count
        return mixtures, list(self.certified)


class OutwardSafeMarginGridMonitor:
    """Outward-rounded IEEE-754 zero-Bonferroni margin grid with repeated tests & transfer.

    Precomputes downward-rounded gain factors `gain_pass[l] = down(1 + lam_l * alpha, 2 ULP)`
    and `gain_fail[l] = down(1 - lam_l * (1 - alpha), 2 ULP)` so EVERY multiplication
    `e[m, l] *= fac[l]` stays strictly <= the exact `Fraction` e-process!
    """

    def __init__(
        self,
        margins: Sequence[float],
        gains: Sequence[float],
        *,
        c_max: float,
        alpha: float = 0.15,
        alpha_0: float = 0.25,
        delta: float = 0.05,
        l_x: float = 0.0,
        l_u: float = 0.0,
        repeat_period: int = 0,
        max_parallel_tests: int = 8,
    ) -> None:
        m_tuple, g_tuple = validate_margin_and_gain_grids(
            margins, gains, c_max=c_max, alpha=alpha, alpha_0=alpha_0, delta=delta
        )
        self.margins = m_tuple
        self.gains = g_tuple
        self.c_max = float(c_max)
        self.alpha = float(alpha)
        self.alpha_0 = float(alpha_0)
        self.delta = float(delta)
        self.l_x = float(l_x)
        self.l_u = float(l_u)
        self.repeat_period = int(repeat_period)
        self.max_parallel_tests = int(max_parallel_tests)

        self.m = len(self.margins)
        self.l = len(self.gains)

        # Conservative downward-rounded step factors (matching C++20 AVX-512 bit-for-bit!)
        self.gain_pass = tuple(
            max(0.0, round_down_ulp(1.0 + lam * self.alpha, ulps=2)) for lam in self.gains
        )
        self.gain_fail = tuple(
            max(0.0, round_down_ulp(1.0 - lam * (1.0 - self.alpha), ulps=2)) for lam in self.gains
        )
        # Conservative downward-rounded exceedance slack budget (alpha_0 - alpha)
        raw_slack = self.alpha_0 - self.alpha
        self.transfer_budget = 0.0 if raw_slack <= 0.0 else max(0.0, round_down_ulp(raw_slack, ulps=4))

        # Threshold for single-test mode (repeat_period == 0) uses exact 1/delta rounded UP
        self.single_threshold = round_up_ulp(1.0 / self.delta, ulps=16)

        self.reset()

    def reset(self) -> None:
        self.step_count: int = 0
        self.next_test_id: int = 1
        self._active_tests: list[_ActiveGridTest] = []
        self._certificates: list[MarginCertificate] = []
        self._x_hist: list[np.ndarray] = []
        self._u_hist: list[np.ndarray] = []
        self._start_new_test(sigma=0, use_single_delta=(self.repeat_period <= 0))

    def _start_new_test(self, *, sigma: int, use_single_delta: bool) -> None:
        tid = self.next_test_id
        self.next_test_id += 1
        if use_single_delta:
            thr = self.single_threshold
        else:
            dr = repeated_test_delta(self.delta, tid)
            thr = round_up_ulp(1.0 / dr, ulps=16)
        e_grid = [[1.0] * self.l for _ in range(self.m)]
        done = [False] * self.m
        self._active_tests.append(
            _ActiveGridTest(test_id=tid, sigma=sigma, threshold=thr, e_grid=e_grid, done=done)
        )
        if len(self._active_tests) > self.max_parallel_tests:
            self._active_tests.pop(0)

    @property
    def primary_e_grid(self) -> list[list[float]]:
        """Return the primary (oldest active) M x L e-value table."""
        return self._active_tests[0].e_grid

    def primary_mixtures(self) -> list[float]:
        """Compute deterministic pairwise-summed gain-mixture E_t(c) for primary test."""
        grid = self.primary_e_grid
        inv_l = round_down_ulp(1.0 / float(self.l), ulps=1)
        return [pairwise_sum_f64(row) * inv_l for row in grid]

    def update(
        self,
        y_loss: float,
        *,
        x_prev: np.ndarray | None = None,
        u_prev: np.ndarray | None = None,
    ) -> MarginGridStepResult:
        """Consume barrier loss `Y_{t-1}` (and optional `(x_{t-1}, u_{t-1})` for transfer check)."""
        if not (math.isfinite(y_loss) and y_loss >= 0.0):
            raise ValueError(f"Invalid barrier loss Y={y_loss}")
        y_val = float(y_loss)

        if x_prev is not None:
            self._x_hist.append(np.asarray(x_prev, dtype=np.float64).copy())
        if u_prev is not None:
            self._u_hist.append(np.asarray(u_prev, dtype=np.float64).copy())

        self.step_count += 1
        inv_l = round_down_ulp(1.0 / float(self.l), ulps=1)
        gp = self.gain_pass
        gf = self.gain_fail

        for test in self._active_tests:
            grid = test.e_grid
            done = test.done
            thr = test.threshold
            tid = test.test_id
            sigma = test.sigma

            for mi, c in enumerate(self.margins):
                exceeded = y_val > c
                fac = gf if exceeded else gp
                row = grid[mi]
                for li in range(self.l):
                    prod = row[li] * fac[li]
                    row[li] = prod if math.isfinite(prod) else 1e300
                if not done[mi]:
                    mix = pairwise_sum_f64(row) * inv_l
                    if mix >= thr:
                        done[mi] = True
                        self._certificates.append(
                            MarginCertificate(
                                margin_idx=mi,
                                margin_value=c,
                                test_id=tid,
                                sigma=sigma,
                                tau=self.step_count,
                            )
                        )

        if self.repeat_period > 0 and (self.step_count % self.repeat_period == 0):
            self._start_new_test(sigma=self.step_count, use_single_delta=False)

        certified_mask = [False] * self.m
        for cert in self._certificates:
            certified_mask[cert.margin_idx] = True

        return MarginGridStepResult(
            step=self.step_count,
            mixtures=self.primary_mixtures(),
            certified_mask=certified_mask,
            num_certificates=len(self._certificates),
        )

    def compute_transfer_risk(
        self,
        cert: MarginCertificate,
        x_curr: np.ndarray | None,
        u_curr: np.ndarray | None,
        delta_dist: float = 0.0,
    ) -> float:
        """Compute conservative upward-rounded transfer risk `d_t(c; sigma, tau)` (Eq. 24)."""
        if not (math.isfinite(delta_dist) and delta_dist >= 0.0):
            raise ValueError(f"delta_dist must be finite >= 0, got {delta_dist}")
        if (self.l_x == 0.0 and self.l_u == 0.0) or not self._x_hist:
            return round_up_ulp(delta_dist, ulps=4) if delta_dist > 0.0 else 0.0

        hi = min(cert.tau, len(self._x_hist))
        lo = min(cert.sigma, hi)
        if lo >= hi:
            return round_up_ulp(delta_dist, ulps=4) if delta_dist > 0.0 else 0.0

        xc = np.asarray(x_curr, dtype=np.float64) if x_curr is not None else None
        uc = np.asarray(u_curr, dtype=np.float64) if u_curr is not None else None
        worst = delta_dist
        for s in range(lo, hi):
            val = delta_dist
            if self.l_x > 0.0 and xc is not None:
                val += self.l_x * float(np.linalg.norm(xc - self._x_hist[s]))
            if self.l_u > 0.0 and uc is not None and s < len(self._u_hist):
                val += self.l_u * float(np.linalg.norm(uc - self._u_hist[s]))
            if val > worst:
                worst = val
        return round_up_ulp(worst, ulps=8) if worst > 0.0 else 0.0

    def select_deployable_margin(
        self,
        *,
        x_curr: np.ndarray | None = None,
        u_curr: np.ndarray | None = None,
        delta_dist: float = 0.0,
    ) -> tuple[float, int | None, float]:
        """Select smallest certified margin `c in D_t` satisfying `d_t(c) <= alpha_0 - alpha`.

        Returns `(c_deploy, margin_idx_or_None, transfer_risk_used)`. Falls back to `c_max`
        whenever `D_t` is empty (Wall H3 / ATK-05).
        """
        best_idx: int | None = None
        best_risk = math.inf
        for cert in self._certificates:
            risk = self.compute_transfer_risk(cert, x_curr, u_curr, delta_dist=delta_dist)
            if risk <= self.transfer_budget and (best_idx is None or cert.margin_idx < best_idx):
                best_idx = cert.margin_idx
                best_risk = risk

        if best_idx is None:
            return self.c_max, None, math.inf
        return self.margins[best_idx], best_idx, best_risk

    def revoke_all_certificates(self) -> None:
        """Immediately revoke certified margins (triggered on DAB shift alarm) -> fallback c_max."""
        self._certificates.clear()
        self._active_tests.clear()
        self._start_new_test(sigma=self.step_count, use_single_delta=(self.repeat_period <= 0))


@dataclass
class DualSafeBarrierStepResult:
    """Unified output of one two-sided SafeBarrier-AV monitoring step."""

    step: int
    dab_receipt: DABStepReceipt
    deployed_margin: float
    certified_margin_idx: int | None
    transfer_risk: float
    fallback_triggered: bool
    primary_mixtures: list[float] = field(default_factory=list)


class DualSafeBarrierMonitor:
    """Fused SafeBarrier-AV Dual Monitor (DAB drift monitor + Zero-Bonferroni margin grid).

    When the DAB monitor alarms (detecting sudden distribution shift / invalid barrier), the
    shield revokes previously certified tight margins, immediately falls back to certified
    `c_max`, and restarts fresh margin tests on post-shift data.
    """

    def __init__(
        self,
        dab: OutwardSafeDABMonitor,
        grid: OutwardSafeMarginGridMonitor,
        *,
        revoke_on_dab_alarm: bool = True,
    ) -> None:
        self.dab = dab
        self.grid = grid
        self.revoke_on_dab_alarm = revoke_on_dab_alarm
        self._revoked_on_alarm = False

    def reset(self, b0: float) -> None:
        self.dab.reset(b0)
        self.grid.reset()
        self._revoked_on_alarm = False

    def step(
        self,
        b_next: float,
        y_loss: float,
        *,
        x_prev: np.ndarray | None = None,
        u_prev: np.ndarray | None = None,
        x_curr: np.ndarray | None = None,
        u_curr: np.ndarray | None = None,
        delta_dist: float = 0.0,
    ) -> DualSafeBarrierStepResult:
        dab_rec = self.dab.update(b_next)
        fallback = False
        if dab_rec.alarm and self.revoke_on_dab_alarm:
            if not self._revoked_on_alarm:
                self.grid.revoke_all_certificates()
                self._revoked_on_alarm = True
            fallback = True
            return DualSafeBarrierStepResult(
                step=dab_rec.step,
                dab_receipt=dab_rec,
                deployed_margin=self.grid.c_max,
                certified_margin_idx=None,
                transfer_risk=math.inf,
                fallback_triggered=True,
                primary_mixtures=self.grid.primary_mixtures(),
            )

        grid_res = self.grid.update(y_loss, x_prev=x_prev, u_prev=u_prev)
        c_dep, c_idx, risk = self.grid.select_deployable_margin(
            x_curr=x_curr, u_curr=u_curr, delta_dist=delta_dist
        )
        return DualSafeBarrierStepResult(
            step=dab_rec.step,
            dab_receipt=dab_rec,
            deployed_margin=c_dep,
            certified_margin_idx=c_idx,
            transfer_risk=risk,
            fallback_triggered=fallback or (c_idx is None),
            primary_mixtures=grid_res.mixtures,
        )
