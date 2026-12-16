# SPDX-License-Identifier: MIT
"""Sealed-Manifest Phase-1 Benchmark, Red-Team & Clarabel->Lean Runner (0 B GPU)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from safebarrier.benchmarks import (
    run_benchmark1_unicycle_shift,
    run_benchmark2_spectral_mcbf,
    run_benchmark3_dae_sos_cbf,
    run_benchmark4_vla_and_avx512,
    write_and_verify_manifest,
)
from safebarrier.lean_emitter import emit_horizon_guard_lean_source, verify_lean_certificate_file
from safebarrier.redteam_suite import run_all_redteam_attacks
from safebarrier.sos_mcbf_synth import (
    synthesize_dae_power_sos_certificate,
    synthesize_quartic_sos_cbf_certificate,
    synthesize_spectral_mcbf_certificate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "bench" / "manifests" / "phase1_manifest.json"
CERTS_DIR = REPO_ROOT / "lean" / "certs"
RESULTS_JSON = REPO_ROOT / "bench" / "results" / "phase1_benchmark_report.json"
RESULTS_MD = REPO_ROOT / "bench" / "results" / "phase1_summary.md"


def _fmt_ci(stat: dict[str, Any], pct: bool = False, digits: int = 3) -> str:
    scale = 100.0 if pct else 1.0
    suf = "%" if pct else ""
    lo, hi = stat["ci95"]
    return f"{stat['mean'] * scale:.{digits}f}{suf} [{lo * scale:.{digits}f}, {hi * scale:.{digits}f}]{suf}"


def _run_lean_certs() -> list[dict[str, Any]]:
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for synth_fn, fname in (
        (synthesize_dae_power_sos_certificate, "dae_power_sos_cbf.lean"),
        (synthesize_quartic_sos_cbf_certificate, "quartic_sos_6x6.lean"),
        (synthesize_spectral_mcbf_certificate, "spectral_mcbf_3x3.lean"),
    ):
        bundle = synth_fn(emit_lean_path=CERTS_DIR / fname, max_compile_seconds=2.0)
        rec = bundle.lean_receipt
        assert rec is not None
        out.append(
            {
                "name": bundle.name,
                "path": str(rec.path.relative_to(REPO_ROOT)),
                "clarabel_status": bundle.clarabel_status,
                "clarabel_solve_ms": bundle.clarabel_solve_ms,
                "float_min_eig": bundle.float_min_eig,
                "exact_min_pivot": float(bundle.ldlt.min_pivot),
                "poly_residual_exact": str(bundle.poly_residual_exact),
                "lean_passed": rec.passed,
                "lean_compile_s": rec.compile_seconds,
                "axioms": list(rec.axioms),
                "empty_axioms": rec.empty_axioms,
            }
        )

    # Also emit & verify patient horizon guard certificate
    hor_path = CERTS_DIR / "patient_horizon_guard.lean"
    src, thm = emit_horizon_guard_lean_source(
        "patient_horizon_guard",
        a_num=101,
        a_den=100,
        k_max=400,
        alpha_num=1,
        alpha_den=20,
        b0_int=25,
        lam_int=4,
        denom=100,
    )
    hor_path.write_text(src, encoding="utf-8")
    rec_h = verify_lean_certificate_file(hor_path, thm, max_compile_seconds=2.0)
    out.append(
        {
            "name": "patient_horizon_guard",
            "path": str(rec_h.path.relative_to(REPO_ROOT)),
            "clarabel_status": "n/a",
            "clarabel_solve_ms": 0.0,
            "float_min_eig": 0.0,
            "exact_min_pivot": 0.0,
            "poly_residual_exact": "0",
            "lean_passed": rec_h.passed,
            "lean_compile_s": rec_h.compile_seconds,
            "axioms": list(rec_h.axioms),
            "empty_axioms": rec_h.empty_axioms,
        }
    )
    return out


def _render_markdown(report: dict[str, Any]) -> str:
    b1 = report["bench1_unicycle"]
    b2 = report["bench2_mcbf"]
    b3 = report["bench3_dae"]
    b4 = report["bench4_vla_avx512"]
    rt = report["redteam_10_attacks"]
    certs = report["emitted_lean_certs"]

    n_certs = sum(1 for c in certs if c["lean_passed"])
    lines: list[str] = [
        "# SafeBarrier-AV Phase-1 Sealed Benchmark & Verification Report",
        "",
        f"- **Manifest SHA-256:** `{report['manifest_sha256']}`",
        f"- **GPU Policy:** `0 B GPU` (`CUDA_VISIBLE_DEVICES={report['cuda_visible_devices']}`)",
        f"- **Bootstrap:** `n_boot = {report['n_boot']}` paired cluster bootstrap 95% CIs",
        f"- **Red-Team Suite:** `{rt['passed']} / {rt['total']}` PASS",
        f"- **Emitted Pure-Init Lean 4.37.0 Certs:** `{n_certs} / {len(certs)}` PASS (< 2 s each)",
        "",
        "## Emitted Clarabel -> Exact-Rational LDL^T -> Lean 4.37.0 Certificates",
        "",
        "| Certificate | Clarabel | Exact Min Pivot | Poly Res | Lean Pass | Compile (s) | Axioms |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in certs:
        ax = "empty" if c["empty_axioms"] else ", ".join(c["axioms"])
        lines.append(
            f"| `{c['name']}` | `{c['clarabel_status']}` | `{c['exact_min_pivot']:.4g}` | "
            f"`{c['poly_residual_exact']}` | `{c['lean_passed']}` | `{c['lean_compile_s']:.3f}` | `{ax}` |"
        )

    v1 = b1["valid_null_calibration"]
    s1 = b1["shift_corridor"]["per_method"]
    imp_b = v1["impatient_theorem4_bound"] * 100.0
    imp_cert = v1["impatient_level_alpha_certified"]
    lines.extend(
        [
            "",
            "## Benchmark 1: Non-i.i.d. Unicycle Corridor Under Sudden Shift",
            "",
            "### Valid-Null Type-I Calibration (alpha = 5%)",
            f"- `SafeBarrier DAB (a = 1, certified level-alpha)`: "
            f"{_fmt_ci(v1['safebarrier_dab_a1_type1'], pct=True, digits=2)}",
            f"- `SafeBarrier DAB Patient (K ln a = 4, certified level-alpha)`: "
            f"{_fmt_ci(v1['safebarrier_dab_patient_type1'], pct=True, digits=2)}",
            f"- `SafeBarrier DAB Impatient (K ln a = -1, honest Thm4 bound={imp_b:.2f}%, "
            f"level_alpha_certified={imp_cert})`: "
            f"{_fmt_ci(v1['safebarrier_dab_impatient_type1'], pct=True, digits=2)}",
            f"- `Direct Monitor (lambda = 1/B)`: "
            f"{_fmt_ci(v1['direct_monitor_type1'], pct=True, digits=2)}",
            f"- `CUSUM / Sequential p-value (optional-stopping breach!)`: "
            f"{_fmt_ci(v1['cusum_pvalue_type1'], pct=True, digits=2)}",
            "",
            "### Sudden Distribution-Shift Corridor (120 episodes, 20 clusters)",
            "",
            "| Method | Safety Viol (%) | CBF Viol (%) | Conservatism (c/c_max) "
            "| Post-Shift Det (%) | Det Delay (steps) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in ("safebarrier_av", "static_cmax", "direct_monitor", "cusum_pvalue", "split_conformal"):
        pm = s1[m]
        lines.append(
            f"| `{m}` | {_fmt_ci(pm['safety_viol'], pct=True, digits=2)} | "
            f"{_fmt_ci(pm['cbf_viol_rate'], pct=True, digits=2)} | "
            f"{_fmt_ci(pm['conservatism'], digits=3)} | "
            f"{_fmt_ci(pm['post_shift_detected'], pct=True, digits=1)} | "
            f"{_fmt_ci(pm['detection_delay'], digits=1)} |"
        )

    c2 = b2["clustered_24_starts"]
    canon2 = b2["canonical_1200step"]
    sp2 = canon2["solve_speedup_vs_full_sdp"]
    lines.extend(
        [
            "",
            "## Benchmark 2: Double-Integrator Nonconvex Pentagon & Spectrahedron MCBF",
            "",
            f"- Canonical 1200-step C++ Spectral-MCBF vs Clarabel Full-Matrix Eq.(30) speedup: **`{sp2:.1f}x`**",
            "",
            "| Filter | Feasibility (%) | Safe Invariant (%) | Mean Solve (us) | Final Goal Dist |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in ("spectral_mcbf_cpp", "full_matrix_eq24", "full_matrix_eq30"):
        pm = c2[m]
        lines.append(
            f"| `{m}` | {_fmt_ci(pm['feasibility_rate'], pct=True, digits=2)} | "
            f"{_fmt_ci(pm['safe_invariant'], pct=True, digits=1)} | "
            f"{_fmt_ci(pm['mean_step_us'], digits=1)} | "
            f"{_fmt_ci(pm['final_goal_dist'], digits=3)} |"
        )

    c3 = b3["clustered_25_inits"]
    canon3 = b3["canonical_8s_4000steps"]
    dp3 = canon3["dae_projected"]
    no3 = canon3["naive_ode"]
    dr3 = canon3["droop_only"]
    lines.extend(
        [
            "",
            "## Benchmark 3: Index-1 Power System DAE SOS-CBF vs Naive ODE-CBF",
            "",
            f"- Canonical 8s (4000-step) DAE-Projected min barrier: `{dp3['min_barrier']:.4f}` "
            f"(max|u|=`{dp3['max_abs_u']:.4f}`) vs Naive ODE min barrier: `{no3['min_barrier']:.4f}` "
            f"(max|u|=`{no3['max_abs_u']:.4f}`) vs Droop-only: `{dr3['min_barrier']:.4f}`",
            "",
            "| Filter | Barrier Safe (%) | Voltage Safe (%) | Min Barrier | Max |u| | Filter Tangency Res |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in ("dae_projected", "naive_ode", "droop_only"):
        pm = c3[m]
        lines.append(
            f"| `{m}` | {_fmt_ci(pm['barrier_safe'], pct=True, digits=1)} | "
            f"{_fmt_ci(pm['voltage_safe'], pct=True, digits=1)} | "
            f"{_fmt_ci(pm['min_barrier'], digits=4)} | "
            f"{_fmt_ci(pm['max_abs_u'], digits=3)} | "
            f"{_fmt_ci(pm['max_filter_tangency_res'], digits=4)} |"
        )

    vla = b4["vla_intervention"]
    avx = b4["avx512_throughput_sweep"]
    h64 = avx["headline_64x8"]
    p95_64 = h64["avx512"]["p95_us"]
    spd_64 = h64["avx512"]["speedup_vs_430us"]
    lines.extend(
        [
            "",
            "## Benchmark 4: Closed-Loop VLA Intervention & < 50 us AVX-512 Sweep",
            "",
            f"- Detected CPU ISA: **`{avx['detected_cpu_isa']}`** | Headline `64 x 8` AVX-512 p95 = "
            f"**`{p95_64:.3f} us`** (`{spd_64:.1f}x` faster than 0.43 ms baseline; "
            f"`< 50 us` = `{avx['meets_sub_50us_p95']}`)",
            "",
            "### VLA Faulty Rollouts (180 episodes, 30 task-init clusters)",
            "",
            "| Policy Mode | Alarm (%) | Unsafe Exit (%) | Task Completed (%) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for m in ("no_stop", "dab_stop_a1", "dab_stop_impatient", "safebarrier_dual_repaired"):
        pm = vla["faulty_180_rollouts"][m]
        lines.append(
            f"| `{m}` | {_fmt_ci(pm['alarm'], pct=True, digits=1)} | "
            f"{_fmt_ci(pm['unsafe'], pct=True, digits=1)} | "
            f"{_fmt_ci(pm['completed'], pct=True, digits=1)} |"
        )

    lines.extend(
        [
            "",
            "### Fused Dual E-Process + Spectral-MCBF-QP Throughput Sweep",
            "",
            "| Grid (M x L) | Scalar p95 (us) | AVX2 p95 (us) | AVX-512 p95 (us) "
            "| Python Ref p95 (us) | AVX-512 vs 0.43 ms |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in avx["grid_sweep"]:
        lines.append(
            f"| `{row['m']} x {row['l']}` | `{row['scalar']['p95_us']:.3f}` | "
            f"`{row['avx2']['p95_us']:.3f}` | **`{row['avx512']['p95_us']:.3f}`** | "
            f"`{row['python_ref']['p95_us']:.1f}` | **`{row['avx512']['speedup_vs_430us']:.1f}x`** |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONUTF8"] = "1"
    t_start = time.perf_counter()

    # Seal manifest BEFORE running any timed benchmarks (Wall H5)
    manifest = write_and_verify_manifest(MANIFEST_PATH)
    print(f"[Manifest Sealed] {MANIFEST_PATH} | sha256={manifest['manifest_sha256'][:16]}...")

    emitted_certs = _run_lean_certs()
    print(f"[Lean Certs] {sum(1 for c in emitted_certs if c['lean_passed'])}/{len(emitted_certs)} PASS")

    redteam = run_all_redteam_attacks()
    print(f"[Red-Team] {redteam['passed']}/{redteam['total']} PASS")

    b1 = run_benchmark1_unicycle_shift(manifest)
    print("[Bench 1] Unicycle shift complete")

    b2 = run_benchmark2_spectral_mcbf(manifest)
    print("[Bench 2] Double-integrator MCBF complete")

    b3 = run_benchmark3_dae_sos_cbf(manifest)
    print("[Bench 3] Index-1 Power DAE complete")

    b4 = run_benchmark4_vla_and_avx512(manifest)
    print("[Bench 4] VLA + AVX-512 sweep complete")

    report: dict[str, Any] = {
        "manifest_sha256": manifest["manifest_sha256"],
        "n_boot": int(manifest["n_boot"]),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "total_wall_seconds": time.perf_counter() - t_start,
        "emitted_lean_certs": emitted_certs,
        "redteam_10_attacks": redteam,
        "bench1_unicycle": b1,
        "bench2_mcbf": b2,
        "bench3_dae": b3,
        "bench4_vla_avx512": b4,
    }

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    RESULTS_MD.write_text(_render_markdown(report), encoding="utf-8")
    print(f"[Saved] {RESULTS_JSON} & {RESULTS_MD} ({report['total_wall_seconds']:.2f} s)")


if __name__ == "__main__":
    main()
