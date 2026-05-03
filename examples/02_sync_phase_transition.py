#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sweep K across the Restrepo-Ott-Hunt sync onset and observe ⟨R⟩.

For each K ∈ {0.25 K_c, 0.5 K_c, K_c, 2 K_c, 4 K_c}, run 600 ticks
of the oscillator subsystem and report the time-averaged R.
"""

from __future__ import annotations

import numpy as np

from substrate_universe import KuramotoRicciEnsemble


def main() -> None:
    n = 32
    gamma = 0.5
    osc_probe = KuramotoRicciEnsemble(n=n, coupling_K=0.0, omega_gamma=gamma, seed=0)
    K_c = osc_probe.critical_K
    print(f"N={n} γ={gamma}  →  K_c = 2γ/(N−1) = {K_c:.4f}\n")

    print(f"{'K/K_c':>7} {'⟨R⟩ (last 300)':>18} {'regime':>14}")
    for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
        K = ratio * K_c
        osc = KuramotoRicciEnsemble(n=n, coupling_K=K, omega_gamma=gamma, seed=42)
        Rs: list[float] = []
        for t in range(600):
            osc.step(dt=0.05)
            if t >= 300:
                Rs.append(osc.order_parameter_R)
        regime = "SYNC" if K > K_c else "INCOHERENT"
        print(f"{ratio:>7.2f} {float(np.mean(Rs)):>18.4f} {regime:>14}")


if __name__ == "__main__":
    main()
