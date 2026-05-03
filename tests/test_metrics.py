# SPDX-License-Identifier: MIT
"""Falsification battery for the metrics module."""

from __future__ import annotations

import numpy as np

from substrate_universe.metrics import (
    compute_kuramoto_R,
    compute_lambda1_proxy,
    compute_pattern_entropy,
)


def test_R_one_for_aligned_phases() -> None:
    theta = np.zeros(16, dtype=np.float64)
    R = compute_kuramoto_R(theta)
    assert abs(R - 1.0) < 1e-12


def test_R_zero_for_uniform_random_phases() -> None:
    rng = np.random.default_rng(0)
    theta = rng.uniform(-np.pi, np.pi, size=10_000).astype(np.float64)
    R = compute_kuramoto_R(theta)
    # Finite-size: ⟨R⟩ ~ 1/√N — at N=10000 that's ~0.01.
    assert R < 0.05


def test_pattern_entropy_zero_for_constant_field() -> None:
    field = np.full((16, 16), 0.5, dtype=np.float64)
    H = compute_pattern_entropy(field, n_bins=8)
    assert abs(H) < 1e-12


def test_pattern_entropy_max_for_uniform_distribution() -> None:
    rng = np.random.default_rng(0)
    field = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float64)
    H = compute_pattern_entropy(field, n_bins=16)
    # Max entropy = log2(16) = 4.0; uniform sample should be close to it.
    assert H > 3.5, f"H={H} expected close to 4.0"


def test_lambda1_proxy_zero_for_pure_decay() -> None:
    """Pure linear decay system: λ_1 should be < 0 (or near zero)."""
    A = np.diag([-1.0, -2.0, -3.0])

    def rhs(x: np.ndarray) -> np.ndarray:
        return A @ x

    state = np.array([1.0, 0.5, -0.3])
    lam = compute_lambda1_proxy(rhs, state, dt=0.01, n_steps=300)
    assert lam < 0.05, f"Decay system: expected λ_1 ≤ 0, got {lam}"


def test_lambda1_proxy_positive_for_unstable_system() -> None:
    """Unstable linear system ẋ = +x: λ_1 ≈ 1.0."""
    A = np.diag([1.0, 0.5])

    def rhs(x: np.ndarray) -> np.ndarray:
        return A @ x

    state = np.array([0.1, 0.1])
    lam = compute_lambda1_proxy(rhs, state, dt=0.01, n_steps=200)
    assert lam > 0.5, f"Unstable system: expected λ_1 ≈ 1.0, got {lam}"
