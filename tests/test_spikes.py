# SPDX-License-Identifier: MIT
"""Falsification battery for AdExPopulation."""

from __future__ import annotations

import numpy as np
import pytest

from substrate_universe.spikes import AdExParams, AdExPopulation


def test_INV_AdEx1_V_finite_at_rest() -> None:
    pop = AdExPopulation(n=4, I_external=0.0, seed=0)
    for _ in range(1000):
        pop.step(dt=0.1)
    assert np.all(np.isfinite(pop.V))
    assert np.all(np.isfinite(pop.w))


def test_INV_AdEx1_V_finite_under_strong_drive() -> None:
    pop = AdExPopulation(n=4, I_external=2000.0, seed=0)
    for _ in range(1000):
        pop.step(dt=0.1)
    assert np.all(np.isfinite(pop.V)), "INV-AdEx1: V went non-finite under strong drive"


def test_INV_AdEx2_spike_rate_monotone_in_input() -> None:
    """Higher input → higher (or equal) spike rate. Tested across 5 levels."""
    rates: list[float] = []
    for drive_pA in (0.0, 200.0, 400.0, 800.0, 1500.0):
        pop = AdExPopulation(n=8, I_external=drive_pA, seed=11)
        for _ in range(2000):
            pop.step(dt=0.1)
        rates.append(pop.spike_rate_hz(dt=0.1))
    # Non-strict monotone (allow 0→0 plateau before threshold).
    for i in range(len(rates) - 1):
        assert rates[i] <= rates[i + 1] + 1e-9, f"INV-AdEx2 VIOLATED at I={i}: rates={rates}"
    # And the highest input must produce a strictly positive rate.
    assert rates[-1] > 0.0


def test_no_spikes_below_threshold() -> None:
    pop = AdExPopulation(n=4, I_external=0.0, seed=0)
    for _ in range(500):
        spikes = pop.step(dt=0.1)
        # Any spike at zero drive would mean V crossed +0 mV from rest.
        assert not np.any(spikes), "Subthreshold drive produced a spike"
    assert int(np.sum(pop.spike_count)) == 0


def test_determinism_same_seed() -> None:
    a = AdExPopulation(n=8, I_external=600.0, seed=42)
    b = AdExPopulation(n=8, I_external=600.0, seed=42)
    for _ in range(500):
        a.step(dt=0.1)
        b.step(dt=0.1)
    assert np.array_equal(a.V, b.V)
    assert np.array_equal(a.spike_count, b.spike_count)


def test_set_input_changes_dynamics() -> None:
    pop = AdExPopulation(n=4, I_external=0.0, seed=0)
    pop.set_input(np.full(4, 1500.0, dtype=np.float64))
    for _ in range(500):
        pop.step(dt=0.1)
    assert int(np.sum(pop.spike_count)) > 0


@pytest.mark.parametrize(
    "kwargs,msg",
    [
        ({"n": 0}, "n must be ≥ 1"),
    ],
)
def test_fail_closed_on_bad_inputs(kwargs: dict[str, int], msg: str) -> None:
    base: dict[str, object] = {"I_external": 0.0, "seed": 0}
    base.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        AdExPopulation(**base)  # type: ignore[arg-type]


def test_AdExParams_defaults_are_brette_gerstner_RS() -> None:
    p = AdExParams()
    # Pin the table-1 constants so a future "tweak" is caught in review.
    assert p.C == 281.0
    assert p.g_L == 30.0
    assert p.E_L == -70.6
    assert p.V_T == -50.4
    assert p.Delta_T == 2.0
    assert p.tau_w == 144.0
