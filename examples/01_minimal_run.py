#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Minimal substrate run: 200 ticks, default config, print metrics every 50."""

from __future__ import annotations

from substrate_universe import SubstrateUniverse, UniverseConfig


def main() -> None:
    u = SubstrateUniverse(UniverseConfig(seed=0))
    print(
        f"K_c (sync onset) = {u.oscillators.critical_K:.4f}; "
        f"K = {u.oscillators.K} → "
        f"{'SUPER' if u.oscillators.K > u.oscillators.critical_K else 'SUB'}critical"
    )
    print(f"{'tick':>5} {'R':>8} {'V':>10} {'H_field':>8} {'rate_Hz':>9}")
    for _ in range(200):
        s = u.tick()
        if s.tick % 50 == 0:
            m = s.metrics
            print(
                f"{s.tick:>5d} {m.R:>8.4f} {m.coupling_potential:>10.4f} "
                f"{m.field_entropy:>8.4f} {m.spike_rate_hz:>9.2f}"
            )

    print(f"\nLedger entries: {len(u.ledger.entries)}")
    print(f"Head digest:    {u.ledger.head_digest()[:16]}…")
    print(f"Chain verifies: {u.ledger.verify_chain()}")


if __name__ == "__main__":
    main()
