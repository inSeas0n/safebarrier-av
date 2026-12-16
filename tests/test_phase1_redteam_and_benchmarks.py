# SPDX-License-Identifier: MIT
"""Phase-1 tests: 10/10 Red-Team Suite, Bootstrap Engine & Sealed 4-Benchmark Audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from safebarrier.benchmarks import (
    canonical_manifest_sha256,
    paired_cluster_bootstrap_ci,
    single_cluster_bootstrap_ci,
)
from safebarrier.redteam_suite import run_all_redteam_attacks

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "bench" / "manifests" / "phase1_manifest.json"
REPORT_PATH = REPO_ROOT / "bench" / "results" / "phase1_benchmark_report.json"


def test_redteam_10_of_10_attacks_caught() -> None:
    report = run_all_redteam_attacks()
    assert report["total"] == 10
    assert report["passed"] == 10, [r for r in report["receipts"] if not r["passed"]]
    assert report["all_passed"] is True
    for rec in report["receipts"]:
        assert rec["naive_broken"] is True, f"{rec['attack_id']} naive baseline did not break"
        assert rec["safebarrier_caught"] is True, f"{rec['attack_id']} not caught"


def test_paired_cluster_bootstrap_ci_invariants() -> None:
    rng = np.random.default_rng(42)
    cids = np.repeat(np.arange(20), 5)
    a = rng.normal(1.0, 0.2, size=100)
    b = a - 0.35 + rng.normal(0.0, 0.05, size=100)

    res1 = paired_cluster_bootstrap_ci(a, b, cids, n_boot=5000, seed=12345)
    res2 = paired_cluster_bootstrap_ci(a, b, cids, n_boot=5000, seed=12345)
    assert res1 == res2  # deterministic seed reproducibility
    assert res1["n_clusters"] == 20
    assert res1["n_obs"] == 100
    assert res1["n_boot"] == 5000
    assert res1["ci95_diff"][0] > 0.20  # paired difference strictly positive
    assert res1["ci95_diff"][0] <= res1["mean_diff_a_minus_b"] <= res1["ci95_diff"][1]

    s1 = single_cluster_bootstrap_ci(a, cids, n_boot=5000, seed=12345)
    assert s1["ci95"][0] <= s1["mean"] <= s1["ci95"][1]


def test_sealed_manifest_and_benchmark_report_integrity() -> None:
    """Verify sealed manifest SHA-256 and Wall H5 headline assertions on generated report."""
    assert MANIFEST_PATH.exists(), "Run `uv run python bench/run_all_benchmarks.py` first"
    assert REPORT_PATH.exists(), "Run `uv run python bench/run_all_benchmarks.py` first"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["manifest_sha256"] == canonical_manifest_sha256(manifest)
    assert manifest["n_boot"] == 5000

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert report["manifest_sha256"] == manifest["manifest_sha256"]
    assert report["cuda_visible_devices"] == "-1"
    assert report["n_boot"] == 5000
    assert report["redteam_10_attacks"]["passed"] == 10

    # All emitted Lean 4.37.0 certs pass under 2 s
    certs = report["emitted_lean_certs"]
    assert len(certs) >= 4
    for c in certs:
        assert c["lean_passed"] is True, f"Emitted cert failed: {c}"
        assert c["lean_compile_s"] < 2.0

    # Bench 1: valid-null DAB preserves level-alpha while CUSUM optional stopping breaches it
    v1 = report["bench1_unicycle"]["valid_null_calibration"]
    assert v1["safebarrier_dab_a1_type1"]["mean"] <= v1["alpha"] + 0.02
    assert v1["safebarrier_dab_patient_type1"]["mean"] <= v1["alpha"] + 0.02
    assert v1["impatient_level_alpha_certified"] is False
    assert v1["cusum_pvalue_type1"]["mean"] > v1["alpha"] + 0.05

    # Bench 2: Spectral-MCBF dominates or matches Full-Matrix Eq.24 feasibility & beats Clarabel SDP latency
    b2 = report["bench2_mcbf"]
    assert b2["canonical_1200step"]["spectral_mcbf_cpp"]["safe_invariant"] == 1.0
    assert b2["canonical_1200step"]["solve_speedup_vs_full_sdp"] >= 10.0
    assert (
        b2["clustered_24_starts"]["spectral_mcbf_cpp"]["feasibility_rate"]["mean"]
        >= b2["clustered_24_starts"]["full_matrix_eq24"]["feasibility_rate"]["mean"]
    )

    # Bench 3: DAE projected SOS-CBF stays safe while naive ODE-CBF fails on canonical 8s rollout
    b3 = report["bench3_dae"]
    assert b3["canonical_8s_4000steps"]["dae_projected"]["barrier_safe"] == 1.0
    assert b3["canonical_8s_4000steps"]["dae_projected"]["min_barrier"] > 0.0
    assert b3["canonical_8s_4000steps"]["naive_ode"]["min_barrier"] < 0.0
    assert b3["canonical_8s_4000steps"]["droop_only"]["min_barrier"] < 0.0
    assert (
        b3["clustered_25_inits"]["dae_projected"]["barrier_safe"]["mean"]
        > b3["clustered_25_inits"]["naive_ode"]["barrier_safe"]["mean"]
    )

    # Bench 4: VLA intervention lowers unsafe exits & AVX-512 64x8 achieves < 50 us p95 (>= 8x speedup)
    b4 = report["bench4_vla_avx512"]
    vla = b4["vla_intervention"]["faulty_180_rollouts"]
    assert vla["safebarrier_dual_repaired"]["unsafe"]["mean"] < vla["no_stop"]["unsafe"]["mean"]
    assert vla["dab_stop_a1"]["unsafe"]["mean"] < vla["no_stop"]["unsafe"]["mean"]
    assert b4["avx512_throughput_sweep"]["meets_sub_50us_p95"] is True
    assert b4["avx512_throughput_sweep"]["meets_8x_speedup"] is True
