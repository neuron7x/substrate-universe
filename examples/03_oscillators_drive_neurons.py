#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cross-coupling demo: Kuramoto coherence R modulates AdEx spike rate.

Compares two universes that differ only by ``oscillators_drive_neurons_pA_per_R``:
when synchronisation rises, the coupled universe pumps extra current
into the AdEx population — and the population spikes faster.
"""

from __future__ import annotations

from substrate_universe import SubstrateUniverse, UniverseConfig


def run(coupling_pA_per_R: float, seed: int = 11) -> tuple[float, float]:
    cfg = UniverseConfig(
        seed=seed,
        grid_shape=(24, 24),
        n_oscillators=24,
        n_neurons=8,
        coupling_K=2.0,
        neuron_drive_pA=400.0,
        oscillators_drive_neurons_pA_per_R=coupling_pA_per_R,
    )
    u = SubstrateUniverse(cfg)
    u.run(500)
    return u.metrics().R, u.metrics().spike_rate_hz


def main() -> None:
    R0, rate0 = run(0.0)
    R1, rate1 = run(400.0)
    print(f"{'mode':<24} {'R':>6} {'spike_rate_Hz':>14}")
    print(f"{'baseline (no coupling)':<24} {R0:>6.4f} {rate0:>14.2f}")
    print(f"{'oscillators → neurons':<24} {R1:>6.4f} {rate1:>14.2f}")
    print(f"\nΔrate = {rate1 - rate0:+.2f} Hz")


if __name__ == "__main__":
    main()
