# SPDX-License-Identifier: MIT
"""substrate_universe — multi-physics tick orchestrator.

Honest scope: this package is NOT "the digital substrate of reality".
It is a thin, well-tested orchestrator that composes four anchored
mechanisms in one deterministic tick loop:

* Reaction-diffusion field (Gray-Scott)         — anchored: Pearson 1993.
* Phase oscillators on a weighted graph          — anchored: Kuramoto 1984;
                                                   Restrepo-Ott-Hunt 2005.
* Adaptive-exponential integrate-and-fire spikes — anchored: Brette &
                                                   Gerstner 2005.
* Evidence ledger (SHA-256 chained snapshots)    — anchored: FIPS 180-4.

Coupling between mechanisms is intentionally minimal: each ticks its
own state, the universe collects the metrics, and the ledger seals a
chained hash. Cross-coupling (e.g. spike-modulated coupling gain) is
implemented as a single, opt-in path; it is NOT load-bearing.

Determinism: every tick is bit-identical for the same seed on the
same hardware/numpy version (see tests/test_determinism.py).
"""

from substrate_universe.fields import GrayScottField
from substrate_universe.ledger import EvidenceLedger, LedgerEntry
from substrate_universe.metrics import (
    UniverseMetrics,
    compute_kuramoto_R,
    compute_lambda1_proxy,
    compute_pattern_entropy,
)
from substrate_universe.oscillators import KuramotoRicciEnsemble
from substrate_universe.spikes import AdExPopulation
from substrate_universe.universe import SubstrateUniverse, UniverseConfig, UniverseState

__all__ = [
    "AdExPopulation",
    "EvidenceLedger",
    "GrayScottField",
    "KuramotoRicciEnsemble",
    "LedgerEntry",
    "SubstrateUniverse",
    "UniverseConfig",
    "UniverseMetrics",
    "UniverseState",
    "compute_kuramoto_R",
    "compute_lambda1_proxy",
    "compute_pattern_entropy",
]

__version__ = "0.1.0"
