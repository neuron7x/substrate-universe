# SPDX-License-Identifier: MIT
"""Coherence + criticality + chaos metrics for the universe state.

All functions are pure-NumPy, deterministic, and operate on the
public state attributes of the three subsystems. They make the
"is the universe interesting" question answerable in numbers,
not adjectives.

INV-MET1 | universal | every metric is finite for any finite input.
INV-MET2 | algebraic | R ∈ [0, 1] (Kuramoto bound).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "UniverseMetrics",
    "compute_kuramoto_R",
    "compute_lambda1_proxy",
    "compute_pattern_entropy",
]

RHSFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]


class UniverseMetrics(NamedTuple):
    """Bundle of metrics emitted by ``SubstrateUniverse.metrics()``."""

    R: float  # Kuramoto order parameter (oscillator coherence)
    coupling_potential: float  # V on the oscillator graph
    field_entropy: float  # Shannon entropy of binarised V-field
    field_total_mass: float  # ΣU + ΣV (RD field)
    spike_rate_hz: float  # mean AdEx population rate
    lambda1_proxy: float  # tangent-vector divergence rate proxy


def compute_kuramoto_R(theta: NDArray[np.float64]) -> float:
    """R = |⟨e^{iθ}⟩| ∈ [0, 1] (INV-MET2)."""
    return float(np.abs(np.mean(np.exp(1j * theta))))


def compute_pattern_entropy(field: NDArray[np.float64], *, n_bins: int = 16) -> float:
    """Shannon entropy of the field histogram (bits).

    Diagnostic for "is the field in a textured pattern or a uniform
    soup?". Uniform field → 0 bits. Maximally textured → log2(n_bins).
    """
    if field.size == 0:
        return 0.0
    hist, _ = np.histogram(field, bins=n_bins)
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def compute_lambda1_proxy(
    rhs_fn: RHSFunction,
    state: NDArray[np.float64],
    *,
    dt: float = 0.01,
    n_steps: int = 200,
    eps: float = 1e-6,
) -> float:
    """Cheap λ_1 proxy: tangent-vector mean exponential growth rate.

    Pick a random unit perturbation; integrate both ``state`` and
    ``state + eps · v`` for ``n_steps``; renormalise ``v`` every step
    to track the dominant Lyapunov direction. Returns the mean of
    ``log(‖v_new‖ / eps) / dt`` over the run.

    NOT a full Lyapunov spectrum — that's Law T2 in GeoSync. This is
    the ONE-NUMBER summary suitable for a tick-loop dashboard.

    INV-MET1: returns finite even for non-chaotic input (≈ 0).
    """
    if dt <= 0.0 or n_steps <= 0 or eps <= 0.0:
        raise ValueError("INV-MET1: dt, n_steps, eps must all be > 0")
    rng = np.random.default_rng(0)
    v = rng.standard_normal(state.shape)
    v = v / (np.linalg.norm(v) + 1e-30) * eps
    x = state.copy()
    log_growth = 0.0
    for _ in range(n_steps):
        # Co-integrate (x, v) under one midpoint step BEFORE updating x.
        # Tangent FD: rhs(x + v) − rhs(x) ≈ J(x) · v for small ‖v‖.
        f1 = rhs_fn(x)
        f1v = rhs_fn(x + v)
        x_mid = x + 0.5 * dt * f1
        v_mid = v + 0.5 * dt * (f1v - f1)
        f2 = rhs_fn(x_mid)
        f2v = rhs_fn(x_mid + v_mid)
        x = x + dt * f2
        v = v + dt * (f2v - f2)

        norm_v = float(np.linalg.norm(v))
        if not np.isfinite(norm_v) or norm_v <= 0.0:
            return 0.0
        log_growth += float(np.log(norm_v / eps))
        v = v / norm_v * eps
    total_T = n_steps * dt
    if total_T <= 0.0:
        return 0.0
    return log_growth / total_T
