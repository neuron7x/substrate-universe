# SPDX-License-Identifier: MIT
"""Falsification battery for KuramotoRicciEnsemble."""

from __future__ import annotations

import numpy as np
import pytest

from substrate_universe.oscillators import KuramotoRicciEnsemble


def test_INV_OSC1_R_in_unit_interval() -> None:
    rng = np.random.default_rng(0)
    osc = KuramotoRicciEnsemble(n=16, coupling_K=0.5, omega_gamma=0.3, seed=1)
    for _ in range(50):
        osc.theta = rng.uniform(-10 * np.pi, 10 * np.pi, size=16).astype(np.float64)
        R = osc.order_parameter_R
        assert 0.0 <= R <= 1.0, f"INV-OSC1 VIOLATED: R={R}"


def test_INV_OSC2_zero_K_zero_omega_no_drift() -> None:
    osc = KuramotoRicciEnsemble(n=8, coupling_K=0.0, omega_gamma=0.0, seed=3)
    theta_initial = osc.theta.copy()
    for _ in range(20):
        osc.step(dt=0.05)
    assert np.allclose(
        osc.theta, theta_initial, atol=1e-12
    ), "INV-OSC2 VIOLATED: zero coupling + zero omega should not drift"


def test_INV_OSC3_potential_monotone_at_zero_omega() -> None:
    """With ω=0 and ANY positive K, V is non-increasing along a trajectory."""
    osc = KuramotoRicciEnsemble(n=12, coupling_K=1.0, omega_gamma=0.0, seed=5)
    # Ensure non-zero starting V.
    Vs = [osc.coupling_potential]
    for _ in range(200):
        osc.step(dt=0.05)
        Vs.append(osc.coupling_potential)
    diffs = np.diff(Vs)
    max_increase = float(np.max(diffs))
    assert max_increase <= 1e-9, f"INV-OSC3 VIOLATED: max dV/dt = {max_increase:.3e} > 1e-9"


def test_supercritical_coupling_drives_R_high() -> None:
    n = 32
    osc = KuramotoRicciEnsemble(n=n, coupling_K=2.0, omega_gamma=0.3, seed=7)
    K_c = osc.critical_K
    # K = 2.0; on K_N with γ=0.3, K_c = 2γ/(N-1) ≈ 0.0194 — strongly supercritical.
    assert osc.K > K_c
    for _ in range(500):
        osc.step(dt=0.05)
    R = osc.order_parameter_R
    assert R > 0.5, f"R={R} after burn-in at K=2.0 ≫ K_c={K_c:.3f}"


def test_critical_K_formula_complete_graph() -> None:
    """K_c = 2γ/(N-1) for the complete graph (textbook)."""
    n = 10
    gamma = 0.4
    osc = KuramotoRicciEnsemble(n=n, coupling_K=0.0, omega_gamma=gamma, seed=0)
    K_c = osc.critical_K
    expected = 2.0 * gamma / (n - 1)
    assert abs(K_c - expected) < 1e-10, f"K_c={K_c} vs expected={expected}"


def test_determinism_same_seed() -> None:
    a = KuramotoRicciEnsemble(n=16, coupling_K=1.0, omega_gamma=0.5, seed=42)
    b = KuramotoRicciEnsemble(n=16, coupling_K=1.0, omega_gamma=0.5, seed=42)
    for _ in range(100):
        a.step(dt=0.05)
        b.step(dt=0.05)
    assert np.array_equal(a.theta, b.theta)
    assert np.array_equal(a.omega, b.omega)


@pytest.mark.parametrize(
    "kwargs,msg",
    [
        ({"n": 1}, "n must be ≥ 2"),
        ({"coupling_K": -0.1}, "coupling_K must be ≥ 0"),
        ({"omega_gamma": -0.5}, "omega_gamma must be ≥ 0"),
    ],
)
def test_fail_closed_on_bad_inputs(kwargs: dict[str, float], msg: str) -> None:
    base: dict[str, float | int] = {"n": 8, "coupling_K": 1.0, "omega_gamma": 0.5}
    base.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        KuramotoRicciEnsemble(**base)  # type: ignore[arg-type]


def test_rejects_signed_adjacency() -> None:
    A = np.array([[0.0, -0.1, 0.0], [-0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="non-negative"):
        KuramotoRicciEnsemble(n=3, adjacency=A)
