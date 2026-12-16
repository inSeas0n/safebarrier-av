# SPDX-License-Identifier: MIT
"""Drop-in command-line interface for SafeBarrier-AV (`safebarrier`, strictly 0 B GPU)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from safebarrier.benchmarks import canonical_manifest_sha256
from safebarrier.lean_emitter import verify_lean_certificate_file
from safebarrier.native_bridge import (
    ISA_AUTO,
    ISA_AVX2,
    ISA_AVX512,
    ISA_SCALAR,
    REPO_ROOT,
    benchmark_native_fused_step,
    detect_native_isa,
)
from safebarrier.redteam_suite import run_all_redteam_attacks

ISA_CLI_MAP = {
    "auto": ISA_AUTO,
    "avx512": ISA_AVX512,
    "avx2": ISA_AVX2,
    "scalar": ISA_SCALAR,
}


def _extract_primary_cert_theorem(lean_src: str) -> str:
    ns_match = re.search(r"^\s*namespace\s+([A-Za-z0-9_.]+)", lean_src, flags=re.MULTILINE)
    ax_matches = re.findall(r"^\s*#print\s+axioms\s+([A-Za-z0-9_.]+)", lean_src, flags=re.MULTILINE)
    if not ax_matches:
        raise ValueError("Certificate missing `#print axioms <theorem>` statement")
    thm = str(ax_matches[-1])
    if ns_match and "." not in thm:
        return f"{ns_match.group(1)}.{thm}"
    return thm


def _cmd_verify_certs(args: argparse.Namespace) -> int:
    certs_dir = Path(args.certs_dir)
    if not certs_dir.is_dir():
        print(f"error: certificates directory not found: {certs_dir}", file=sys.stderr)
        return 1
    files = sorted(certs_dir.glob("*.lean"))
    if not files:
        print(f"error: no .lean certificates found in {certs_dir}", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    all_passed = True
    for cert_path in files:
        src = cert_path.read_text(encoding="utf-8")
        thm = _extract_primary_cert_theorem(src)
        rec = verify_lean_certificate_file(
            cert_path,
            thm,
            max_compile_seconds=float(args.max_seconds),
        )
        if not rec.passed:
            all_passed = False
        results.append(
            {
                "file": cert_path.name,
                "theorem": rec.theorem_name,
                "passed": rec.passed,
                "compile_seconds": round(rec.compile_seconds, 4),
                "axioms": list(rec.axioms),
                "empty_axioms": rec.empty_axioms,
            }
        )

    payload = {
        "certs_dir": str(certs_dir),
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "all_passed": all_passed,
        "certificates": results,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"SafeBarrier-AV Lean 4.37.0 Certificate Audit: {payload['passed']}/{payload['total']} PASS")
        for r in results:
            status = "PASS" if r["passed"] else "FAIL"
            ax_label = "[]" if r["empty_axioms"] else str(r["axioms"])
            print(f"  [{status}] {r['file']} ({r['compile_seconds']:.3f}s) {r['theorem']} axioms={ax_label}")
    return 0 if all_passed else 1


def _cmd_redteam(args: argparse.Namespace) -> int:
    report = run_all_redteam_attacks()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"SafeBarrier-AV Red-Team Suite: {report['passed']}/{report['total']} PASS")
        for rec in report["receipts"]:
            status = "PASS" if rec["passed"] else "FAIL"
            print(f"  [{status}] {rec['attack_id']} {rec['name']}: {rec['evidence']}")
    return 0 if report["all_passed"] else 1


def _cmd_bench_latency(args: argparse.Namespace) -> int:
    isa_code = ISA_CLI_MAP[args.isa]
    detected = detect_native_isa()
    stats = benchmark_native_fused_step(
        m=int(args.m),
        n_gains=int(args.gains),
        isa_mode=isa_code,
        warmup_iters=int(args.warmup),
        measure_iters=int(args.iters),
    )
    speedup_vs_430us = 430.0 / stats.p95_us if stats.p95_us > 0.0 else 0.0
    payload = {
        "detected_isa": detected,
        "requested_isa": args.isa,
        "isa_used": stats.isa_used,
        "m": stats.m,
        "n_gains": stats.n_gains,
        "iters": stats.iters,
        "min_us": round(stats.min_us, 4),
        "p50_us": round(stats.p50_us, 4),
        "p95_us": round(stats.p95_us, 4),
        "p99_us": round(stats.p99_us, 4),
        "mean_us": round(stats.mean_us, 4),
        "speedup_vs_430us": round(speedup_vs_430us, 2),
        "sub_50us_p95": stats.p95_us < 50.0,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"SafeBarrier-AV Native Fused Shield ({stats.m}x{stats.n_gains}, isa={stats.isa_used}, "
            f"detected={detected}, iters={stats.iters}):"
        )
        print(
            f"  p50={stats.p50_us:.3f} us | p95={stats.p95_us:.3f} us | p99={stats.p99_us:.3f} us | "
            f"speedup vs 430 us = {speedup_vs_430us:.1f}x"
        )
    return 0 if stats.p95_us < 50.0 else 1


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    report_path = Path(args.report)
    if not manifest_path.is_file() or not report_path.is_file():
        print(
            f"error: sealed manifest/report not found ({manifest_path}, {report_path})",
            file=sys.stderr,
        )
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    recomputed = canonical_manifest_sha256(manifest)
    manifest_ok = (manifest.get("manifest_sha256") == recomputed) and (
        report.get("manifest_sha256") == recomputed
    )

    certs = report.get("emitted_lean_certs", [])
    rt = report.get("redteam_10_attacks", {})
    b4_sweep = report.get("bench4_vla_avx512", {}).get("avx512_throughput_sweep", {})
    headline_avx512 = b4_sweep.get("headline_64x8", {}).get("avx512", {})
    p95_us = headline_avx512.get("p95_us")
    speedup = headline_avx512.get("speedup_vs_430us")
    payload = {
        "manifest_sha256": recomputed,
        "manifest_intact": manifest_ok,
        "cuda_visible_devices": report.get("cuda_visible_devices"),
        "n_boot": report.get("n_boot"),
        "emitted_lean_certs_passed": sum(1 for c in certs if c.get("lean_passed")),
        "emitted_lean_certs_total": len(certs),
        "redteam_passed": rt.get("passed", 0),
        "redteam_total": rt.get("total", 0),
        "headline_64x8_p95_us": round(float(p95_us), 4) if p95_us is not None else None,
        "headline_speedup_vs_430us": round(float(speedup), 1) if speedup is not None else None,
        "meets_sub_50us_p95": b4_sweep.get("meets_sub_50us_p95"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("SafeBarrier-AV Sealed Phase-1 Audit Summary (0 B GPU)")
        print(f"  Manifest SHA-256 : {recomputed} ({'INTACT' if manifest_ok else 'MISMATCH'})")
        print(
            f"  Emitted Lean 4   : {payload['emitted_lean_certs_passed']}/{payload['emitted_lean_certs_total']} PASS"
        )
        print(f"  Red-Team Suite   : {payload['redteam_passed']}/{payload['redteam_total']} PASS")
        print(
            f"  64x8 AVX-512 p95 : {payload['headline_64x8_p95_us']} us "
            f"({payload['headline_speedup_vs_430us']}x vs 430 us baseline)"
        )
    return 0 if manifest_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safebarrier",
        description="SafeBarrier-AV: Proof-Carrying Anytime-Valid Hybrid Control Barrier Shield (0 B GPU).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_certs = sub.add_parser(
        "verify-certs",
        help="Verify all emitted standalone Pure-Init Lean 4.37.0 certificates.",
    )
    p_certs.add_argument(
        "--certs-dir",
        default=str(REPO_ROOT / "lean" / "certs"),
        help="Directory containing emitted .lean certificates (default: lean/certs).",
    )
    p_certs.add_argument(
        "--max-seconds",
        type=float,
        default=10.0,
        help="Max allowed compile time per certificate in seconds (default: 10.0).",
    )
    p_certs.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_certs.set_defaults(func=_cmd_verify_certs)

    p_rt = sub.add_parser("redteam", help="Run all 10 adversarial soundness red-team attacks.")
    p_rt.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_rt.set_defaults(func=_cmd_redteam)

    p_bench = sub.add_parser(
        "bench-latency",
        help="Benchmark native C++20 fused Dual E-Process + Spectral-MCBF step latency.",
    )
    p_bench.add_argument("--m", type=int, default=64, help="Margin grid size M (default: 64).")
    p_bench.add_argument("--gains", type=int, default=8, help="Betting gains L (default: 8).")
    p_bench.add_argument("--warmup", type=int, default=1000, help="Warmup iterations (default: 1000).")
    p_bench.add_argument("--iters", type=int, default=2000, help="Measured iterations (default: 2000).")
    p_bench.add_argument(
        "--isa",
        choices=("auto", "avx512", "avx2", "scalar"),
        default="auto",
        help="ISA dispatch target (default: auto).",
    )
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_bench.set_defaults(func=_cmd_bench_latency)

    p_sum = sub.add_parser("audit-summary", help="Verify and print sealed Phase-1 audit summary.")
    p_sum.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "bench" / "manifests" / "phase1_manifest.json"),
        help="Path to sealed phase1_manifest.json.",
    )
    p_sum.add_argument(
        "--report",
        default=str(REPO_ROOT / "bench" / "results" / "phase1_benchmark_report.json"),
        help="Path to sealed phase1_benchmark_report.json.",
    )
    p_sum.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_sum.set_defaults(func=_cmd_audit_summary)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
