# SPDX-License-Identifier: MIT
"""Adaptive-exponential integrate-and-fire (AdEx) spiking population.

ANCHORED: Brette, R. & Gerstner, W. (2005)
*Adaptive Exponential Integrate-and-Fire Model as an Effective
Description of Neuronal Activity.* J. Neurophysiol. 94, 3637-3642.

Equations (per neuron i):

    C · dV_i/dt  =  −g_L · (V_i − E_L)  +  g_L · Δ_T · exp((V_i − V_T)/Δ_T)
                    −  w_i  +  I_i(t)

    τ_w · dw_i/dt  =  a · (V_i − E_L)  −  w_i

    spike when V_i ≥ V_thresh: V_i ← V_reset, w_i ← w_i + b.

INV-AdEx1 | universal | V finite at every step (no NaN/Inf).
INV-AdEx2 | universal | spike rate R(I) is non-decreasing in input I
                        on the depolarising branch.

Default parameters reproduce the "regular spiking" (RS) cortical
neuron from Brette-Gerstner Table 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["AdExPopulation", "AdExParams"]


@dataclass(frozen=True, slots=True)
class AdExParams:
    """Brette-Gerstner regular-spiking defaults (table 1)."""

    C: float = 281.0  # pF
    g_L: float = 30.0  # nS
    E_L: float = -70.6  # mV
    V_T: float = -50.4  # mV (sharpness threshold)
    Delta_T: float = 2.0  # mV
    a: float = 4.0  # nS — sub-threshold adaptation
    tau_w: float = 144.0  # ms
    b: float = 0.0805  # nA — spike-triggered adaptation
    V_reset: float = -70.6  # mV
    V_thresh: float = 0.0  # mV — explicit cap (above this we count a spike)


class AdExPopulation:
    """Vectorised AdEx population with explicit-Euler integration.

    Parameters
    ----------
    n:
        Number of neurons.
    I_external:
        Constant external drive ``I`` per neuron (pA). Default 0.
        Pass an array of shape ``(n,)`` for per-neuron drive.
    params:
        Override default Brette-Gerstner parameters.
    seed:
        RNG seed for the membrane initialisation.
    """

    def __init__(
        self,
        n: int,
        *,
        I_external: float | NDArray[np.float64] = 0.0,
        params: AdExParams = AdExParams(),
        seed: int = 0,
    ) -> None:
        if n < 1:
            raise ValueError(f"AdEx: n must be ≥ 1, got {n}")
        self.n = int(n)
        self.params = params
        rng = np.random.default_rng(seed)
        # Initialise V slightly below V_T to break symmetry deterministically.
        self.V: NDArray[np.float64] = (params.E_L + rng.uniform(-2.0, 2.0, size=n)).astype(
            np.float64
        )
        self.w: NDArray[np.float64] = np.zeros(n, dtype=np.float64)
        if isinstance(I_external, (int, float)):
            self.I: NDArray[np.float64] = np.full(n, float(I_external), dtype=np.float64)
        else:
            arr = np.asarray(I_external, dtype=np.float64)
            if arr.shape != (n,):
                raise ValueError(f"AdEx: I_external shape {arr.shape} ≠ ({n},)")
            self.I = arr
        self._step: int = 0
        self._spike_count: NDArray[np.int64] = np.zeros(n, dtype=np.int64)

    def set_input(self, I_external: NDArray[np.float64]) -> None:
        """Update the external drive in-place."""
        if I_external.shape != (self.n,):
            raise ValueError(f"AdEx: I_external shape {I_external.shape} ≠ ({self.n},)")
        self.I = np.asarray(I_external, dtype=np.float64)

    def step(self, *, dt: float = 0.1) -> NDArray[np.bool_]:
        """One explicit-Euler step (dt in ms). Returns boolean spike mask."""
        if dt <= 0.0:
            raise ValueError(f"AdEx: dt must be > 0, got {dt}")
        p = self.params

        # Cap the exponential to keep V finite under explicit Euler.
        # This mirrors standard Brette-Gerstner numerics.
        exp_arg = np.minimum((self.V - p.V_T) / p.Delta_T, 50.0)
        dV = (
            -p.g_L * (self.V - p.E_L) + p.g_L * p.Delta_T * np.exp(exp_arg) - self.w + self.I
        ) / p.C
        dw = (p.a * (self.V - p.E_L) - self.w) / p.tau_w
        self.V = self.V + dt * dV
        self.w = self.w + dt * dw

        # Detect spikes, reset, register.
        spikes = self.V >= p.V_thresh
        self.V[spikes] = p.V_reset
        self.w[spikes] += p.b
        self._spike_count[spikes] += 1
        self._step += 1
        return spikes

    # --- diagnostics ---------------------------------------------------------

    @property
    def spike_count(self) -> NDArray[np.int64]:
        return self._spike_count.copy()

    def spike_rate_hz(self, *, dt: float, total_steps: int | None = None) -> float:
        """Mean spike rate in Hz over the run so far.

        ``dt`` is in ms; total_steps defaults to the current step count.
        """
        steps = total_steps if total_steps is not None else self._step
        if steps == 0:
            return 0.0
        elapsed_s = steps * dt * 1e-3
        return float(np.mean(self._spike_count) / elapsed_s)

    @property
    def step_count(self) -> int:
        return self._step
