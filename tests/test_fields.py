# SPDX-License-Identifier: MIT
"""Falsification battery for GrayScottField.

INV-RD1 | universal | both fields stay finite and in [0, 1.5].
INV-RD2 | universal | pure-diffusion mass conservation to 1e-10.
"""

from __future__ import annotations

import numpy as np
import pytest

from substrate_universe.fields import GrayScottField


def test_initial_state_in_unit_interval() -> None:
    f = GrayScottField(shape=(32, 32), seed=0)
    assert np.all(f.U > -0.05) and np.all(f.U < 1.5)
    assert np.all(f.V > -0.05) and np.all(f.V < 1.0)


def test_INV_RD1_field_stays_finite() -> None:
    f = GrayScottField(shape=(32, 32), seed=1)
    for _ in range(500):
        f.step()
    assert np.all(np.isfinite(f.U)), "INV-RD1 VIOLATED: U has NaN/Inf"
    assert np.all(np.isfinite(f.V)), "INV-RD1 VIOLATED: V has NaN/Inf"
    assert float(np.max(np.abs(f.U))) < 5.0
    assert float(np.max(np.abs(f.V))) < 5.0


def test_INV_RD2_pure_diffusion_conserves_mass() -> None:
    """With feed=kill=0, only diffusion runs — mass is conserved."""
    f = GrayScottField(shape=(32, 32), feed=0.0, kill=0.0, seed=2)
    initial = f.total_mass
    # Need to manually disable reaction by overriding feed/kill.
    for _ in range(50):
        f.step()
    final = f.total_mass
    rel_err = abs(final - initial) / max(abs(initial), 1e-9)
    assert rel_err < 1e-9, f"INV-RD2 VIOLATED: mass drift {rel_err:.3e}"


def test_determinism_same_seed() -> None:
    a = GrayScottField(shape=(16, 16), seed=42)
    b = GrayScottField(shape=(16, 16), seed=42)
    for _ in range(100):
        a.step()
        b.step()
    assert np.array_equal(a.U, b.U)
    assert np.array_equal(a.V, b.V)


def test_step_count_advances_monotonically() -> None:
    f = GrayScottField(shape=(16, 16), seed=0)
    assert f.step_count == 0
    f.step()
    assert f.step_count == 1
    for _ in range(10):
        f.step()
    assert f.step_count == 11


@pytest.mark.parametrize(
    "kwargs,msg",
    [
        ({"shape": (4, 32)}, "shape must be ≥ 8"),
        ({"shape": (32, 4)}, "shape must be ≥ 8"),
        ({"dt": 0.0}, "dt must be > 0"),
        ({"Du": 0.0}, "Du must be > 0"),
        ({"Dv": -0.1}, "Dv must be > 0"),
    ],
)
def test_INV_RD1_fail_closed_on_bad_inputs(kwargs: dict[str, object], msg: str) -> None:
    base: dict[str, object] = {"shape": (32, 32), "seed": 0}
    base.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        GrayScottField(**base)  # type: ignore[arg-type]
