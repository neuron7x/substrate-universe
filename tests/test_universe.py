# SPDX-License-Identifier: MIT
"""Integration tests for SubstrateUniverse."""

from __future__ import annotations

import math

from substrate_universe.universe import SubstrateUniverse, UniverseConfig


def test_default_universe_runs_clean() -> None:
    u = SubstrateUniverse()
    states = u.run(50)
    assert len(states) == 50
    assert u.tick_count == 50
    final = states[-1]
    m = final.metrics
    assert math.isfinite(m.R)
    assert 0.0 <= m.R <= 1.0
    assert math.isfinite(m.coupling_potential)
    assert math.isfinite(m.field_entropy)
    assert math.isfinite(m.field_total_mass)
    assert math.isfinite(m.spike_rate_hz)
    assert m.spike_rate_hz >= 0.0


def test_INV_UNI1_universe_deterministic() -> None:
    cfg = UniverseConfig(seed=7, grid_shape=(24, 24), n_oscillators=8, n_neurons=4)
    a = SubstrateUniverse(cfg)
    b = SubstrateUniverse(cfg)
    states_a = a.run(30)
    states_b = b.run(30)
    assert a.ledger.head_digest() == b.ledger.head_digest()
    assert states_a[-1].head_digest == states_b[-1].head_digest
    for sa, sb in zip(states_a, states_b):
        assert sa.tick == sb.tick
        assert sa.metrics == sb.metrics


def test_INV_UNI3_ledger_chain_verifies_after_long_run() -> None:
    u = SubstrateUniverse(UniverseConfig(grid_shape=(16, 16), n_oscillators=8, n_neurons=4))
    u.run(120)
    assert u.ledger.verify_chain() is True
    assert len(u.ledger.entries) >= 12  # ledger_every=10


def test_cross_coupling_oscillators_drive_neurons_increases_rate() -> None:
    """With cross-coupling enabled, supercritical R lifts the spike rate."""
    base = SubstrateUniverse(
        UniverseConfig(
            seed=11,
            grid_shape=(16, 16),
            n_oscillators=16,
            n_neurons=8,
            coupling_K=2.0,
            neuron_drive_pA=400.0,
            oscillators_drive_neurons_pA_per_R=0.0,
        )
    )
    coupled = SubstrateUniverse(
        UniverseConfig(
            seed=11,
            grid_shape=(16, 16),
            n_oscillators=16,
            n_neurons=8,
            coupling_K=2.0,
            neuron_drive_pA=400.0,
            oscillators_drive_neurons_pA_per_R=400.0,
        )
    )
    base.run(300)
    coupled.run(300)
    base_rate = base.metrics().spike_rate_hz
    coupled_rate = coupled.metrics().spike_rate_hz
    assert (
        coupled_rate >= base_rate
    ), f"Cross-coupled rate ({coupled_rate}) should be ≥ base ({base_rate})"


def test_lambda1_proxy_finite_on_kuramoto_ensemble() -> None:
    """The proxy is finite and bounded on a real Kuramoto ensemble.

    Note: a *single*-vector Lyapunov proxy on a centre-manifold system
    (synchronised Kuramoto has one zero exponent and the rest negative)
    can converge to any of the negative directions — so we do NOT
    assert sign here. We only pin finiteness and a wide bound; the
    full spectrum belongs to GeoSync's Law T2 (Benettin QR), not this
    one-number summary.
    """
    u = SubstrateUniverse(
        UniverseConfig(
            seed=3,
            n_oscillators=8,
            coupling_K=2.0,
            omega_gamma=0.5,
        )
    )
    u.run(100)
    lam = u.lambda1_estimate(dt=0.02, n_steps=200)
    assert math.isfinite(lam), f"λ_1 proxy must be finite, got {lam}"
    assert -2.0 < lam < 2.0, f"λ_1 proxy = {lam} outside reasonable bound"


def test_run_returns_empty_for_zero_ticks() -> None:
    u = SubstrateUniverse()
    out = u.run(0)
    assert out == []
    assert u.tick_count == 0
