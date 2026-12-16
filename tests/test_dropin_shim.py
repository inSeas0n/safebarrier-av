# SPDX-License-Identifier: MIT
"""Drop-in Python shim and `safebarrier` CLI tests (strictly 0 B GPU)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from safebarrier import (
    SafeBarrierShield,
    SafeBarrierViolationError,
    __version__,
    certify_gram_to_lean,
    guard_control_step,
)
from safebarrier.cli import main as cli_main

LEAN_MAX_COMPILE_S = float(os.environ.get("SAFEBARRIER_LEAN_MAX_SECONDS", "2.0"))


def test_version_and_dropin_shield_calm_and_alarm() -> None:
    assert __version__ == "1.0.0"
    state_x4 = [0.0, 0.5, 0.0, 0.5]
    u_nom2 = [2.5, 2.0]

    with SafeBarrierShield(c_max=0.055, dab_a=1.01, b0=0.2, fail_closed_on_alarm=False) as sh:
        dec = guard_control_step(sh, b_next=0.2, y_loss=0.0, state_x4=state_x4, u_nom2=u_nom2)
        assert dec.step == 1
        assert dec.mcbf_feasible is True
        assert not dec.dab_alarm
        assert len(dec.safe_action) == 2
        assert dec.isa_used in ("avx512", "avx2", "scalar")
        as_dict = dec.to_dict()
        assert as_dict["step"] == 1

    # Fail-closed rejections: impatient a < 1 with require_level_alpha=True & negative barrier B < 0
    with pytest.raises(SafeBarrierViolationError):
        SafeBarrierShield(dab_a=0.5, require_level_alpha=True)

    with SafeBarrierShield(b0=0.2) as sh, pytest.raises(SafeBarrierViolationError):
        sh.step(-0.1, 0.0, state_x4, u_nom2)


def test_dropin_certify_gram_to_lean_accepts_pd_and_rejects_forged(tmp_path: Path) -> None:
    pd_gram = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    receipt = certify_gram_to_lean(
        "dropin_pd_2x2",
        pd_gram,
        tmp_path / "dropin_pd_2x2.lean",
        max_compile_seconds=max(LEAN_MAX_COMPILE_S, 5.0),
    )
    assert receipt.passed
    assert (tmp_path / "dropin_pd_2x2.lean").is_file()

    forged_gram = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(SafeBarrierViolationError):
        certify_gram_to_lean("forged_indef", forged_gram, tmp_path / "forged.lean")


def test_cli_subcommands_json_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    rc_sum = cli_main(["audit-summary", "--json"])
    assert rc_sum == 0
    data_sum = json.loads(capsys.readouterr().out)
    assert data_sum["manifest_intact"] is True
    assert data_sum["redteam_passed"] == 10
    assert data_sum["emitted_lean_certs_passed"] == 4
    assert data_sum["headline_64x8_p95_us"] < 1.0
    assert data_sum["headline_speedup_vs_430us"] > 800.0

    rc_rt = cli_main(["redteam", "--json"])
    assert rc_rt == 0
    data_rt = json.loads(capsys.readouterr().out)
    assert data_rt["all_passed"] is True
    assert data_rt["passed"] == 10

    rc_bench = cli_main(["bench-latency", "--warmup", "100", "--iters", "300", "--json"])
    assert rc_bench == 0
    data_bench = json.loads(capsys.readouterr().out)
    assert data_bench["sub_50us_p95"] is True

    rc_certs = cli_main(["verify-certs", "--max-seconds", str(max(LEAN_MAX_COMPILE_S, 5.0)), "--json"])
    assert rc_certs == 0
    data_certs = json.loads(capsys.readouterr().out)
    assert data_certs["all_passed"] is True
    assert data_certs["passed"] == 4
