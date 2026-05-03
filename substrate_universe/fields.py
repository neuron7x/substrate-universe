# SPDX-License-Identifier: MIT
"""Gray-Scott reaction-diffusion field on a 2-D periodic grid.

ANCHORED: Pearson, J. E. (1993) *Complex Patterns in a Simple System.*
Science 261, 189-192. Equations:

    ∂U/∂t = D_u · ∇²U − U·V²  +  F·(1 − U)
    ∂V/∂t = D_v · ∇²V + U·V²  − (F + k)·V

with periodic boundaries and explicit Euler integration. The
parameter pairs (F, k) ∈ {(0.0367, 0.0649), (0.054, 0.063), …}
produce stable spots, stripes, or worms — the canonical Turing zoo.

INV-RD1 | universal | both fields stay in [0, 1.5] for the canonical
                     parameter range and stable_dt below; no NaN/Inf.
INV-RD2 | universal | total mass change per step is bounded by the
                     reaction terms; pure diffusion preserves mass to
                     1e-10 in float64.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = ["GrayScottField", "FieldSnapshot"]


class FieldSnapshot(NamedTuple):
    """Lightweight snapshot of the U-V field state."""

    U: NDArray[np.float64]
    V: NDArray[np.float64]
    step: int


def _laplacian5(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """5-point periodic Laplacian. Pure-NumPy, vectorised."""
    return (
        np.roll(arr, 1, axis=0)
        + np.roll(arr, -1, axis=0)
        + np.roll(arr, 1, axis=1)
        + np.roll(arr, -1, axis=1)
        - 4.0 * arr
    )


class GrayScottField:
    """Gray-Scott reaction-diffusion field with periodic boundaries.

    Parameters
    ----------
    shape:
        Grid shape ``(H, W)``.
    feed:
        Feed rate ``F``. Default 0.0367 — Pearson's "spots" regime.
    kill:
        Kill rate ``k``. Default 0.0649.
    Du, Dv:
        Diffusion coefficients. Default ``(0.16, 0.08)``; ratio of 2
        keeps Turing instability for the default (F, k).
    dt:
        Timestep. Default 1.0 (the canonical Pearson value; any larger
        violates the explicit-Euler stability bound for these D, F, k).
    seed:
        RNG seed for the initial perturbation.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        feed: float = 0.0367,
        kill: float = 0.0649,
        Du: float = 0.16,
        Dv: float = 0.08,
        dt: float = 1.0,
        seed: int = 0,
    ) -> None:
        if any(s < 8 for s in shape):
            raise ValueError(f"INV-RD1: shape must be ≥ 8 per axis, got {shape}")
        if dt <= 0.0:
            raise ValueError(f"INV-RD1: dt must be > 0, got {dt}")
        for name, val in (("Du", Du), ("Dv", Dv)):
            if val <= 0.0:
                raise ValueError(f"INV-RD1: {name} must be > 0, got {val}")
        self.feed = float(feed)
        self.kill = float(kill)
        self.Du = float(Du)
        self.Dv = float(Dv)
        self.dt = float(dt)
        self._step: int = 0

        rng = np.random.default_rng(seed)
        h, w = shape
        # Initial: U=1.0 everywhere, V=0.0 except for a small central seed.
        self.U: NDArray[np.float64] = np.ones((h, w), dtype=np.float64)
        self.V: NDArray[np.float64] = np.zeros((h, w), dtype=np.float64)
        ch, cw = h // 2, w // 2
        ph, pw = max(2, h // 16), max(2, w // 16)
        self.U[ch - ph : ch + ph, cw - pw : cw + pw] = 0.5
        self.V[ch - ph : ch + ph, cw - pw : cw + pw] = 0.25
        # Tiny noise breaks the symmetry deterministically.
        noise = rng.normal(0.0, 0.01, size=(h, w))
        self.U += noise
        self.V += np.abs(noise) * 0.5

    def step(self) -> None:
        """One explicit-Euler integration step."""
        Lu = _laplacian5(self.U)
        Lv = _laplacian5(self.V)
        UV2 = self.U * self.V * self.V
        dU = self.Du * Lu - UV2 + self.feed * (1.0 - self.U)
        dV = self.Dv * Lv + UV2 - (self.feed + self.kill) * self.V
        self.U = self.U + self.dt * dU
        self.V = self.V + self.dt * dV
        self._step += 1

    def snapshot(self) -> FieldSnapshot:
        return FieldSnapshot(U=self.U.copy(), V=self.V.copy(), step=self._step)

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def total_mass(self) -> float:
        """Sum of U+V — diagnostic for INV-RD2."""
        return float(np.sum(self.U) + np.sum(self.V))
