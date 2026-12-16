# SPDX-License-Identifier: MIT
"""Python ctypes bridge to the zero-dep C++20 AVX-512 / AVX2 / scalar runtime shield DLL.

Every C ABI entrypoint carries explicit `.argtypes` and `.restype` (zero default c_int
x64 pointer truncation) and supports runtime ISA selection (`scalar`, `avx2`, `avx512`, `auto`)
for cross-ISA bit-exact parity auditing and `< 50 us` latency verification.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ISA_SCALAR = 0
ISA_AVX2 = 1
ISA_AVX512 = 2
ISA_AUTO = 3

ISA_NAMES = {
    ISA_SCALAR: "scalar",
    ISA_AVX2: "avx2",
    ISA_AVX512: "avx512",
    ISA_AUTO: "auto",
}

SB_OK = 0
SB_ERR_INVALID_ARG = -1
SB_ERR_NONMONOTONE_GRID = -2
SB_ERR_OVERBET_GAIN = -3
SB_ERR_IMPATIENT_REJECTED = -4
SB_ERR_INVALID_BARRIER = -5
SB_ERR_INVALID_LOSS = -6

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DLL_PATH = REPO_ROOT / "build" / (
    "safebarrier_shield.dll" if sys.platform == "win32" else "libsafebarrier_shield.so"
)
VCVARS64_PATH = Path(
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
)


class _SbStepResult(ctypes.Structure):
    _fields_ = [
        ("step", ctypes.c_int32),
        ("dab_alarm", ctypes.c_int32),
        ("certified_count", ctypes.c_int32),
        ("deployed_margin_idx", ctypes.c_int32),
        ("fallback_triggered", ctypes.c_int32),
        ("isa_used", ctypes.c_int32),
        ("dab_lam_used", ctypes.c_double),
        ("dab_evidence", ctypes.c_double),
        ("dab_threshold", ctypes.c_double),
        ("deployed_margin", ctypes.c_double),
        ("min_mixture", ctypes.c_double),
        ("max_mixture", ctypes.c_double),
    ]


class _SbMcbfInfo(ctypes.Structure):
    _fields_ = [
        ("feasible", ctypes.c_int32),
        ("pent_active_idx", ctypes.c_int32),
        ("lam_pent", ctypes.c_double),
        ("lam_spec", ctypes.c_double),
        ("eig_residual", ctypes.c_double),
        ("c_margin_used", ctypes.c_double),
    ]


class _SbHorizonInfo(ctypes.Structure):
    _fields_ = [
        ("level_alpha_certified", ctypes.c_int32),
        ("episode_bound", ctypes.c_double),
        ("step_bound", ctypes.c_double),
        ("threshold_at_step", ctypes.c_double),
    ]


class _SbBenchStats(ctypes.Structure):
    _fields_ = [
        ("isa_used", ctypes.c_int32),
        ("m", ctypes.c_int32),
        ("l", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("min_us", ctypes.c_double),
        ("p50_us", ctypes.c_double),
        ("p95_us", ctypes.c_double),
        ("p99_us", ctypes.c_double),
        ("max_us", ctypes.c_double),
        ("mean_us", ctypes.c_double),
        ("sink_checksum", ctypes.c_double),
    ]


@dataclass(frozen=True)
class NativeStepResult:
    step: int
    dab_alarm: bool
    certified_count: int
    deployed_margin_idx: int | None
    fallback_triggered: bool
    isa_used: int
    dab_lam_used: float
    dab_evidence: float
    dab_threshold: float
    deployed_margin: float
    min_mixture: float
    max_mixture: float


@dataclass(frozen=True)
class NativeMCBFInfo:
    feasible: bool
    pent_active_idx: int
    lam_pent: float
    lam_spec: float
    eig_residual: float
    c_margin_used: float


@dataclass(frozen=True)
class NativeBenchStats:
    isa_used: str
    m: int
    n_gains: int
    iters: int
    min_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    max_us: float
    mean_us: float
    sink_checksum: float


def _detect_posix_simd_flags(arch: str) -> list[str]:
    req = arch.upper()
    if req == "SCALAR":
        return []
    cpu_flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if sys.platform.startswith("linux") and cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("flags"):
                _, _, rhs = line.partition(":")
                cpu_flags.update(rhs.strip().split())
                break
    if req == "AVX512" and {"avx512f", "avx512dq", "avx512vl"} <= cpu_flags:
        return ["-mavx512f", "-mavx512dq", "-mavx512vl"]
    if req in ("AVX512", "AVX2") and "avx2" in cpu_flags:
        return ["-mavx2"]
    return []


def build_native_shield_dll(
    *,
    arch: str = "AVX512",
    out_path: Path | None = None,
) -> Path:
    """Compile native C++20 runtime shield shared library (MSVC on Windows, g++/clang++ on POSIX; 0 B GPU)."""
    dst = out_path if out_path is not None else DEFAULT_DLL_PATH
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = REPO_ROOT / "src" / "cpp" / "safebarrier_c_abi.cpp"
    inc = REPO_ROOT / "include"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    if sys.platform == "win32":
        obj = dst.with_suffix(".obj")
        arch_flag = f"/arch:{arch}" if arch.upper() in ("AVX512", "AVX2") else ""
        cmd_str = (
            f'"{VCVARS64_PATH}" >nul && cl /nologo /O2 {arch_flag} /std:c++20 /fp:precise '
            f'/EHsc /W3 /I"{inc}" /LD "{src}" /Fo:"{obj}" /Fe:"{dst}"'
        )
        proc = subprocess.run(
            ["cmd", "/c", cmd_str],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"MSVC build failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return dst

    cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
    simd_flags = _detect_posix_simd_flags(arch)
    cmd = [
        cxx,
        "-O3",
        "-std=c++20",
        "-ffp-contract=off",
        "-DSAFEBARRIER_BUILD_DLL",
        f"-I{inc}",
        "-shared",
        "-fPIC",
        *simd_flags,
        str(src),
        "-o",
        str(dst),
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"POSIX C++20 build failed (rc={proc.returncode}, cmd={cmd}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return dst


def _configure_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.sb_detect_isa.argtypes = []
    lib.sb_detect_isa.restype = ctypes.c_int32

    lib.sb_theorem4_bound.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_SbHorizonInfo),
    ]
    lib.sb_theorem4_bound.restype = ctypes.c_int32

    lib.sb_shield_create.argtypes = [
        c_dbl_p,
        ctypes.c_int32,
        c_dbl_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
    ]
    lib.sb_shield_create.restype = ctypes.c_void_p

    lib.sb_shield_destroy.argtypes = [ctypes.c_void_p]
    lib.sb_shield_destroy.restype = None

    lib.sb_shield_reset.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.sb_shield_reset.restype = ctypes.c_int32

    lib.sb_eprocess_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_SbStepResult),
    ]
    lib.sb_eprocess_step.restype = ctypes.c_int32

    lib.sb_eprocess_get_mixtures.argtypes = [ctypes.c_void_p, c_dbl_p, ctypes.c_int32]
    lib.sb_eprocess_get_mixtures.restype = ctypes.c_int32

    lib.sb_eprocess_get_certified.argtypes = [ctypes.c_void_p, c_u8_p, ctypes.c_int32]
    lib.sb_eprocess_get_certified.restype = ctypes.c_int32

    lib.sb_spectral_mcbf_step.argtypes = [
        c_dbl_p,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        ctypes.POINTER(_SbMcbfInfo),
    ]
    lib.sb_spectral_mcbf_step.restype = ctypes.c_int32

    lib.sb_fused_shield_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        ctypes.POINTER(_SbStepResult),
        ctypes.POINTER(_SbMcbfInfo),
    ]
    lib.sb_fused_shield_step.restype = ctypes.c_int32

    lib.sb_dae_power_cbf_step.argtypes = [
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.sb_dae_power_cbf_step.restype = ctypes.c_int32

    lib.sb_benchmark_fused_step.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_SbBenchStats),
    ]
    lib.sb_benchmark_fused_step.restype = ctypes.c_int32

    return lib


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_DEFAULT_LIB: ctypes.CDLL | None = None


def load_native_lib(dll_path: Path | None = None, *, auto_build: bool = True) -> ctypes.CDLL:
    """Load the compiled C++20 runtime shield DLL with strict ABI typing."""
    global _DEFAULT_LIB
    if dll_path is None and _DEFAULT_LIB is not None:
        return _DEFAULT_LIB
    path = (dll_path if dll_path is not None else DEFAULT_DLL_PATH).resolve()
    if path in _LIB_CACHE:
        lib = _LIB_CACHE[path]
        if dll_path is None:
            _DEFAULT_LIB = lib
        return lib
    if not path.exists():
        if auto_build:
            build_native_shield_dll(out_path=path)
        else:
            raise FileNotFoundError(f"Native shield DLL not found: {path}")
    lib = _configure_abi(ctypes.CDLL(str(path)))
    _LIB_CACHE[path] = lib
    if dll_path is None:
        _DEFAULT_LIB = lib
    return lib


def detect_native_isa(dll_path: Path | None = None) -> str:
    lib = load_native_lib(dll_path)
    code = int(lib.sb_detect_isa())
    return ISA_NAMES.get(code, f"unknown({code})")


def native_theorem4_bound(
    alpha: float,
    a: float,
    k_max: int,
    step: int,
    *,
    require_level_alpha: bool = False,
    dll_path: Path | None = None,
) -> tuple[int, dict[str, float | bool]]:
    lib = load_native_lib(dll_path)
    info = _SbHorizonInfo()
    rc = int(
        lib.sb_theorem4_bound(
            float(alpha),
            float(a),
            int(k_max),
            int(step),
            1 if require_level_alpha else 0,
            ctypes.byref(info),
        )
    )
    return rc, {
        "level_alpha_certified": bool(info.level_alpha_certified),
        "episode_bound": float(info.episode_bound),
        "step_bound": float(info.step_bound),
        "threshold_at_step": float(info.threshold_at_step),
    }


def _convert_step(raw: _SbStepResult) -> NativeStepResult:
    return NativeStepResult(
        step=int(raw.step),
        dab_alarm=bool(raw.dab_alarm),
        certified_count=int(raw.certified_count),
        deployed_margin_idx=None if raw.deployed_margin_idx < 0 else int(raw.deployed_margin_idx),
        fallback_triggered=bool(raw.fallback_triggered),
        isa_used=int(raw.isa_used),
        dab_lam_used=float(raw.dab_lam_used),
        dab_evidence=float(raw.dab_evidence),
        dab_threshold=float(raw.dab_threshold),
        deployed_margin=float(raw.deployed_margin),
        min_mixture=float(raw.min_mixture),
        max_mixture=float(raw.max_mixture),
    )


def _convert_mcbf(raw: _SbMcbfInfo) -> NativeMCBFInfo:
    return NativeMCBFInfo(
        feasible=bool(raw.feasible),
        pent_active_idx=int(raw.pent_active_idx),
        lam_pent=float(raw.lam_pent),
        lam_spec=float(raw.lam_spec),
        eig_residual=float(raw.eig_residual),
        c_margin_used=float(raw.c_margin_used),
    )


class NativeSafeBarrierShield:
    """Managed Python wrapper around the native C++20 AVX-512 Dual E-Process + MCBF-QP shield."""

    def __init__(
        self,
        margins: Sequence[float],
        gains: Sequence[float],
        *,
        c_max: float,
        alpha_grid: float = 0.15,
        alpha_0: float = 0.25,
        delta_grid: float = 0.05,
        dab_alpha: float = 0.05,
        dab_a: float = 1.0,
        dab_k_max: int = 400,
        dab_gamma: float = 0.92,
        dab_u_cap: float = 100.0,
        require_level_alpha: bool = False,
        direct_mode: bool = False,
        revoke_on_alarm: bool = True,
        dll_path: Path | None = None,
    ) -> None:
        self._handle: int | None = None
        self._lib = load_native_lib(dll_path)
        self.m = len(margins)
        self.l = len(gains)
        m_arr = (ctypes.c_double * self.m)(*(float(x) for x in margins))
        g_arr = (ctypes.c_double * self.l)(*(float(x) for x in gains))
        err = ctypes.c_int32(0)
        handle = self._lib.sb_shield_create(
            m_arr,
            self.m,
            g_arr,
            self.l,
            float(c_max),
            float(alpha_grid),
            float(alpha_0),
            float(delta_grid),
            float(dab_alpha),
            float(dab_a),
            int(dab_k_max),
            float(dab_gamma),
            float(dab_u_cap),
            1 if require_level_alpha else 0,
            1 if direct_mode else 0,
            1 if revoke_on_alarm else 0,
            ctypes.byref(err),
        )
        if not handle:
            raise ValueError(f"Native sb_shield_create rejected configuration (err={err.value})")
        self._handle: int | None = int(handle)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.sb_shield_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> NativeSafeBarrierShield:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self, b0: float) -> None:
        assert self._handle is not None
        rc = int(self._lib.sb_shield_reset(ctypes.c_void_p(self._handle), float(b0)))
        if rc != SB_OK:
            raise ValueError(f"Native sb_shield_reset failed (err={rc}) for b0={b0}")

    def step_eprocess(
        self,
        b_next: float,
        y_loss: float,
        *,
        transfer_risk: float = 0.0,
        isa_mode: int = ISA_AUTO,
    ) -> NativeStepResult:
        assert self._handle is not None
        res = _SbStepResult()
        rc = int(
            self._lib.sb_eprocess_step(
                ctypes.c_void_p(self._handle),
                int(isa_mode),
                float(b_next),
                float(y_loss),
                float(transfer_risk),
                ctypes.byref(res),
            )
        )
        if rc != SB_OK:
            raise ValueError(f"Native sb_eprocess_step rejected input (err={rc})")
        return _convert_step(res)

    def get_mixtures(self) -> np.ndarray:
        assert self._handle is not None
        buf = np.empty(self.m, dtype=np.float64)
        rc = int(
            self._lib.sb_eprocess_get_mixtures(
                ctypes.c_void_p(self._handle),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.m,
            )
        )
        if rc < 0:
            raise RuntimeError(f"sb_eprocess_get_mixtures failed (err={rc})")
        return buf

    def get_certified(self) -> np.ndarray:
        assert self._handle is not None
        buf = np.empty(self.m, dtype=np.uint8)
        rc = int(
            self._lib.sb_eprocess_get_certified(
                ctypes.c_void_p(self._handle),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.m,
            )
        )
        if rc < 0:
            raise RuntimeError(f"sb_eprocess_get_certified failed (err={rc})")
        return buf.astype(bool)

    def fused_step(
        self,
        b_next: float,
        y_loss: float,
        x4: Sequence[float] | np.ndarray,
        u_nom2: Sequence[float] | np.ndarray,
        *,
        transfer_risk: float = 0.0,
        gamma_cbf: float = 0.2,
        u_bound: float = 15.0,
        isa_mode: int = ISA_AUTO,
    ) -> tuple[np.ndarray, NativeStepResult, NativeMCBFInfo]:
        assert self._handle is not None
        x_arr = (ctypes.c_double * 4)(*(float(v) for v in x4))
        u_arr = (ctypes.c_double * 2)(*(float(v) for v in u_nom2))
        u_out = (ctypes.c_double * 2)()
        sres = _SbStepResult()
        minfo = _SbMcbfInfo()
        rc = int(
            self._lib.sb_fused_shield_step(
                ctypes.c_void_p(self._handle),
                int(isa_mode),
                float(b_next),
                float(y_loss),
                float(transfer_risk),
                x_arr,
                u_arr,
                float(gamma_cbf),
                float(u_bound),
                u_out,
                ctypes.byref(sres),
                ctypes.byref(minfo),
            )
        )
        if rc != SB_OK:
            raise ValueError(f"Native sb_fused_shield_step failed (err={rc})")
        return (
            np.array([u_out[0], u_out[1]], dtype=np.float64),
            _convert_step(sres),
            _convert_mcbf(minfo),
        )


def native_spectral_mcbf_step(
    x4: Sequence[float] | np.ndarray,
    u_nom2: Sequence[float] | np.ndarray,
    *,
    gamma_cbf: float = 0.2,
    c_margin: float = 0.0,
    u_bound: float = 15.0,
    dll_path: Path | None = None,
) -> tuple[np.ndarray, NativeMCBFInfo]:
    lib = load_native_lib(dll_path)
    x_arr = (ctypes.c_double * 4)(*(float(v) for v in x4))
    u_arr = (ctypes.c_double * 2)(*(float(v) for v in u_nom2))
    u_out = (ctypes.c_double * 2)()
    info = _SbMcbfInfo()
    lib.sb_spectral_mcbf_step(
        x_arr,
        u_arr,
        float(gamma_cbf),
        float(c_margin),
        float(u_bound),
        u_out,
        ctypes.byref(info),
    )
    return np.array([u_out[0], u_out[1]], dtype=np.float64), _convert_mcbf(info)


def native_dae_power_cbf_step(
    x4: Sequence[float] | np.ndarray,
    u_nom: float,
    *,
    alpha_cbf: float = 1.0,
    projected: bool = True,
    u_bound: float = 10.0,
    dll_path: Path | None = None,
) -> tuple[float, float, bool]:
    lib = load_native_lib(dll_path)
    x_arr = (ctypes.c_double * 4)(*(float(v) for v in x4))
    u_out = ctypes.c_double(0.0)
    tang = ctypes.c_double(0.0)
    feas = int(
        lib.sb_dae_power_cbf_step(
            x_arr,
            float(u_nom),
            float(alpha_cbf),
            1 if projected else 0,
            float(u_bound),
            ctypes.byref(u_out),
            ctypes.byref(tang),
        )
    )
    return float(u_out.value), float(tang.value), bool(feas)


def benchmark_native_fused_step(
    *,
    m: int = 64,
    n_gains: int = 8,
    isa_mode: int = ISA_AVX512,
    warmup_iters: int = 2000,
    measure_iters: int = 2000,
    dll_path: Path | None = None,
) -> NativeBenchStats:
    lib = load_native_lib(dll_path)
    stats = _SbBenchStats()
    rc = int(
        lib.sb_benchmark_fused_step(
            int(m),
            int(n_gains),
            int(isa_mode),
            int(warmup_iters),
            int(measure_iters),
            ctypes.byref(stats),
        )
    )
    if rc != SB_OK:
        raise RuntimeError(f"sb_benchmark_fused_step failed (err={rc})")
    return NativeBenchStats(
        isa_used=ISA_NAMES.get(int(stats.isa_used), str(stats.isa_used)),
        m=int(stats.m),
        n_gains=int(stats.l),
        iters=int(stats.iters),
        min_us=float(stats.min_us),
        p50_us=float(stats.p50_us),
        p95_us=float(stats.p95_us),
        p99_us=float(stats.p99_us),
        max_us=float(stats.max_us),
        mean_us=float(stats.mean_us),
        sink_checksum=float(stats.sink_checksum),
    )
