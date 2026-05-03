# SPDX-License-Identifier: MIT
"""SubstrateUniverse — the tick orchestrator.

Composes:

* GrayScottField        — reaction-diffusion field on a 2-D grid.
* KuramotoRicciEnsemble — phase oscillators on a non-negative graph.
* AdExPopulation        — adaptive exponential integrate-and-fire neurons.
* EvidenceLedger        — chained SHA-256 audit of universe state.

The universe is intentionally "loose": each subsystem evolves under
its own integrator and timescale; the universe collects metrics and
seals the ledger. A single optional cross-coupling channel —
``oscillators_drive_neurons`` — translates the Kuramoto order
parameter R into an additive current to the AdEx population. It is
opt-in, and its only effect is to make examples more interesting; it
does not alter the falsification battery.

INV-UNI1 | universal | tick is bit-identical for the same
                       (config, seed) pair on the same hardware.
INV-UNI2 | universal | every emitted metrics tuple has all-finite
                       values; failure to satisfy the contract of any
                       subsystem propagates as ValueError.
INV-UNI3 | universal | the ledger chain verifies after any number of
                       ticks (verify_chain() == True).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from substrate_universe.fields import GrayScottField
from substrate_universe.ledger import EvidenceLedger
from substrate_universe.metrics import (
    UniverseMetrics,
    compute_pattern_entropy,
)
from substrate_universe.oscillators import KuramotoRicciEnsemble
from substrate_universe.spikes import AdExParams, AdExPopulation

__all__ = ["SubstrateUniverse", "UniverseConfig", "UniverseState"]


@dataclass(frozen=True, slots=True)
class UniverseConfig:
    """Static configuration for the universe.

    Defaults are chosen so that a 1000-tick run on a laptop CPU
    completes in under 5 seconds and produces non-trivial dynamics
    in all three subsystems.
    """

    grid_shape: tuple[int, int] = (48, 48)
    n_oscillators: int = 24
    n_neurons: int = 16
    seed: int = 0

    # Subsystem timesteps.
    field_dt: float = 1.0
    oscillator_dt: float = 0.05
    neuron_dt_ms: float = 0.5

    # Subsystem parameters.
    coupling_K: float = 1.0
    omega_gamma: float = 0.5
    feed: float = 0.0367
    kill: float = 0.0649
    Du: float = 0.16
    Dv: float = 0.08

    # External neuron drive (constant pA per neuron).
    neuron_drive_pA: float = 600.0

    # Cross-coupling: scale the synchronisation order parameter R into
    # an additive current to the AdEx neurons. 0.0 disables.
    oscillators_drive_neurons_pA_per_R: float = 0.0

    # Ledger cadence: seal an entry every N ticks.
    ledger_every: int = 10


class UniverseState(NamedTuple):
    """Snapshot of the universe at one tick.

    Provides the metrics the tick loop emits and the bare-minimum
    state needed to resume / replay (left for future v2).
    """

    tick: int
    metrics: UniverseMetrics
    head_digest: str


class SubstrateUniverse:
    """Tick-loop orchestrator over the four subsystems."""

    def __init__(self, config: UniverseConfig | None = None) -> None:
        self.config: UniverseConfig = config if config is not None else UniverseConfig()
        cfg = self.config
        self.field = GrayScottField(
            shape=cfg.grid_shape,
            feed=cfg.feed,
            kill=cfg.kill,
            Du=cfg.Du,
            Dv=cfg.Dv,
            dt=cfg.field_dt,
            seed=cfg.seed,
        )
        self.oscillators = KuramotoRicciEnsemble(
            n=cfg.n_oscillators,
            coupling_K=cfg.coupling_K,
            omega_gamma=cfg.omega_gamma,
            seed=cfg.seed + 1,
        )
        self.neurons = AdExPopulation(
            n=cfg.n_neurons,
            I_external=cfg.neuron_drive_pA,
            params=AdExParams(),
            seed=cfg.seed + 2,
        )
        self.ledger = EvidenceLedger()
        self._tick: int = 0

    # --- core tick ----------------------------------------------------------

    def tick(self) -> UniverseState:
        """Advance every subsystem one step and emit a metrics snapshot."""
        cfg = self.config

        # 1) Reaction-diffusion field.
        self.field.step()

        # 2) Phase oscillators.
        self.oscillators.step(dt=cfg.oscillator_dt)

        # 3) Optional cross-coupling: order parameter → neuron drive.
        if cfg.oscillators_drive_neurons_pA_per_R > 0.0:
            R = self.oscillators.order_parameter_R
            extra = cfg.oscillators_drive_neurons_pA_per_R * R
            self.neurons.set_input(
                np.full(cfg.n_neurons, cfg.neuron_drive_pA + extra, dtype=np.float64)
            )

        # 4) AdEx neurons.
        self.neurons.step(dt=cfg.neuron_dt_ms)

        # 5) Metrics.
        metrics = self.metrics()

        # 6) Ledger seal (every ledger_every ticks plus tick 0).
        head_digest = self.ledger.head_digest()
        if self._tick % cfg.ledger_every == 0:
            payload = {
                "tick": self._tick,
                "R": metrics.R,
                "V": metrics.coupling_potential,
                "field_entropy": metrics.field_entropy,
                "field_mass": metrics.field_total_mass,
                "spike_rate_hz": metrics.spike_rate_hz,
            }
            entry = self.ledger.append(tick=self._tick, payload=payload)
            head_digest = entry.digest

        self._tick += 1
        return UniverseState(tick=self._tick - 1, metrics=metrics, head_digest=head_digest)

    def run(self, n_ticks: int) -> list[UniverseState]:
        """Run ``n_ticks`` and return the list of emitted states.

        For long runs, prefer iterating ``tick()`` and accumulating only
        what you need — this stores every state.
        """
        if n_ticks < 0:
            raise ValueError(f"INV-UNI1: n_ticks must be ≥ 0, got {n_ticks}")
        return [self.tick() for _ in range(n_ticks)]

    # --- diagnostics --------------------------------------------------------

    def metrics(self) -> UniverseMetrics:
        cfg = self.config
        R = self.oscillators.order_parameter_R
        V = self.oscillators.coupling_potential
        ent = compute_pattern_entropy(self.field.V, n_bins=16)
        mass = self.field.total_mass
        rate = self.neurons.spike_rate_hz(dt=cfg.neuron_dt_ms)
        # λ_1 proxy is intentionally not run every tick — it's a dedicated
        # diagnostic call (see metrics.compute_lambda1_proxy). We expose
        # 0.0 here as a placeholder; downstream may replace via
        # SubstrateUniverse.lambda1_estimate(...).
        lambda1: float = 0.0
        return UniverseMetrics(
            R=R,
            coupling_potential=V,
            field_entropy=ent,
            field_total_mass=mass,
            spike_rate_hz=rate,
            lambda1_proxy=lambda1,
        )

    def lambda1_estimate(
        self,
        *,
        dt: float = 0.01,
        n_steps: int = 200,
        eps: float = 1e-6,
    ) -> float:
        """Run the λ_1 proxy on the oscillator subsystem.

        Self-contained: builds an RHS closure over the current
        adjacency and frequencies and evaluates the tangent-vector
        growth rate. Pure diagnostic — does not advance the universe.
        """
        from substrate_universe.metrics import compute_lambda1_proxy

        A = self.oscillators.A
        omega = self.oscillators.omega
        K = self.oscillators.K

        def rhs(theta: NDArray[np.float64]) -> NDArray[np.float64]:
            delta = theta[None, :] - theta[:, None]
            return np.asarray(omega + K * np.sum(A * np.sin(delta), axis=1), dtype=np.float64)

        return compute_lambda1_proxy(
            rhs, self.oscillators.theta.copy(), dt=dt, n_steps=n_steps, eps=eps
        )

    @property
    def tick_count(self) -> int:
        return self._tick
