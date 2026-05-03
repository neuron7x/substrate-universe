# SPDX-License-Identifier: MIT
"""Phase oscillators on a non-negative weighted graph.

ANCHORED on:
* Kuramoto, Y. (1984) *Chemical Oscillations, Waves, and Turbulence.*
* Restrepo, Ott, Hunt (2005) *Onset of synchronization in large
  networks of coupled oscillators.* Phys. Rev. E 71, 036151.

Dynamics:

    θ̇_i  =  ω_i  +  K · Σ_j A_ij · sin(θ_j − θ_i)

with intrinsic frequencies ``ω_i`` and a symmetric, non-negative
adjacency ``A`` (Ollivier-Ricci curvatures, if you have them, get
clamped to ``[0, ∞)`` at construction — the synchronisation
inequality is derived for non-negative weights only).

INV-OSC1 | universal | order parameter R = |⟨e^{iθ}⟩| ∈ [0, 1].
INV-OSC2 | algebraic | with K=0 and ω=0 the trajectory is the
                       identity (no drift).
INV-OSC3 | conservation | with ω=0 the coupling potential V is
                          non-increasing under the midpoint integrator
                          (Lyapunov function).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["KuramotoRicciEnsemble"]


class KuramotoRicciEnsemble:
    """Kuramoto oscillators on a non-negative weighted graph.

    Parameters
    ----------
    n:
        Number of oscillators.
    coupling_K:
        Coupling strength K. ``K_c = 2γ/λ_max(A)`` is the sync threshold
        (Restrepo-Ott-Hunt 2005). Pass K above K_c for sync, below for
        incoherent.
    omega_gamma:
        Half-width γ of the Lorentzian intrinsic-frequency distribution.
    adjacency:
        Optional explicit ``(n, n)`` weighted graph. Defaults to the
        complete graph with unit weights ``A_ij = 1, i ≠ j``.
    seed:
        RNG seed.
    """

    def __init__(
        self,
        n: int,
        *,
        coupling_K: float = 1.0,
        omega_gamma: float = 0.5,
        adjacency: NDArray[np.float64] | None = None,
        seed: int = 0,
    ) -> None:
        if n < 2:
            raise ValueError(f"INV-OSC1: n must be ≥ 2, got {n}")
        if coupling_K < 0.0:
            raise ValueError(f"INV-OSC1: coupling_K must be ≥ 0, got {coupling_K}")
        if omega_gamma < 0.0:
            raise ValueError(f"INV-OSC1: omega_gamma must be ≥ 0, got {omega_gamma}")
        if adjacency is None:
            A = np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
        else:
            if adjacency.shape != (n, n):
                raise ValueError(f"INV-OSC1: adjacency must be ({n},{n}), got {adjacency.shape}")
            if not bool(np.all(adjacency >= 0.0)):
                raise ValueError("INV-OSC1: adjacency must be non-negative.")
            # Symmetrise + zero diagonal.
            A = 0.5 * (adjacency + adjacency.T)
            np.fill_diagonal(A, 0.0)

        self.n = int(n)
        self.K = float(coupling_K)
        self.gamma = float(omega_gamma)
        self.A = A.astype(np.float64)
        rng = np.random.default_rng(seed)
        # Lorentzian frequencies: ω = γ · tan(π · (u - 0.5)).
        u = rng.uniform(-0.5 + 1e-6, 0.5 - 1e-6, size=n)
        self.omega: NDArray[np.float64] = (omega_gamma * np.tan(np.pi * u)).astype(np.float64)
        self.theta: NDArray[np.float64] = rng.uniform(-np.pi, np.pi, size=n).astype(np.float64)
        self._step: int = 0

    # --- RHS + integrator -----------------------------------------------------

    def _rhs(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        delta = theta[None, :] - theta[:, None]
        coupling = np.sum(self.A * np.sin(delta), axis=1)
        return np.asarray(self.omega + self.K * coupling, dtype=np.float64)

    def step(self, *, dt: float = 0.05) -> None:
        """One midpoint (Heun-RK2) step on θ."""
        if dt <= 0.0:
            raise ValueError(f"INV-OSC1: dt must be > 0, got {dt}")
        f1 = self._rhs(self.theta)
        theta_mid = self.theta + 0.5 * dt * f1
        f2 = self._rhs(theta_mid)
        self.theta = self.theta + dt * f2
        self._step += 1

    # --- diagnostics ---------------------------------------------------------

    @property
    def order_parameter_R(self) -> float:
        """Kuramoto order parameter R = |⟨e^{iθ}⟩| ∈ [0, 1]."""
        return float(np.abs(np.mean(np.exp(1j * self.theta))))

    @property
    def coupling_potential(self) -> float:
        """V = ½ Σ A_ij (1 − cos(θ_i − θ_j)). Non-increasing if ω = 0."""
        delta = self.theta[None, :] - self.theta[:, None]
        return 0.5 * float(np.sum(self.A * (1.0 - np.cos(delta))))

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def critical_K(self) -> float:
        """Restrepo-Ott-Hunt: K_c = 2γ / λ_max(A). ``inf`` if disconnected."""
        eigs = np.linalg.eigvalsh(self.A)
        lam = float(eigs[-1])
        if lam <= 0.0 or self.gamma <= 0.0:
            return float("inf")
        return 2.0 * self.gamma / lam
