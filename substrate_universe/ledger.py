# SPDX-License-Identifier: MIT
"""Evidence ledger — chained SHA-256 snapshots of universe state.

ANCHORED: NIST FIPS 180-4 (SHA-256). The ledger is a tamper-evident
hash chain: each entry's ``digest`` includes the previous entry's
digest, so any retroactive modification breaks the chain.

INV-LED1 | universal | digest_n  =  sha256(prev_digest || canonical_payload).
                       Length 64 hex characters, lowercase.
INV-LED2 | universal | tampering with any prior entry breaks the
                       chain at every later entry (verified via
                       ``LedgerEntry.verify_chain``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

__all__ = ["EvidenceLedger", "LedgerEntry"]

_GENESIS_DIGEST = "0" * 64


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One sealed observation in the chain.

    Attributes
    ----------
    seq:
        Monotonic sequence number, starting at 0.
    tick:
        Universe tick at which the snapshot was taken.
    payload:
        Canonical observable dict (keys are sorted, values are floats /
        ints / strings only — no arrays). Encoded via ``json.dumps``
        with ``sort_keys=True`` to make the digest stable.
    prev_digest:
        Digest of the entry at ``seq - 1``; ``"0"·64`` for ``seq == 0``.
    digest:
        ``sha256(prev_digest + canonical_payload_json)`` as 64-char
        lowercase hex.
    """

    seq: int
    tick: int
    payload: dict[str, float | int | str]
    prev_digest: str
    digest: str


def _canonical_json(payload: dict[str, float | int | str]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_digest(prev_digest: str, payload: dict[str, float | int | str]) -> str:
    h = hashlib.sha256()
    h.update(prev_digest.encode("ascii"))
    h.update(b"|")
    h.update(_canonical_json(payload).encode("utf-8"))
    return h.hexdigest()


@dataclass(slots=True)
class EvidenceLedger:
    """Append-only chain of LedgerEntry."""

    entries: list[LedgerEntry] = field(default_factory=list)

    def append(self, *, tick: int, payload: dict[str, Any]) -> LedgerEntry:
        """Seal a new observation."""
        # Coerce payload to scalar-only — hash stability requires it.
        clean: dict[str, float | int | str] = {}
        for k, v in payload.items():
            if isinstance(v, bool):
                clean[k] = int(v)
            elif isinstance(v, (int, float, str)):
                clean[k] = v
            else:
                clean[k] = str(v)
        prev = self.entries[-1].digest if self.entries else _GENESIS_DIGEST
        seq = len(self.entries)
        digest = _compute_digest(prev, clean)
        entry = LedgerEntry(seq=seq, tick=int(tick), payload=clean, prev_digest=prev, digest=digest)
        self.entries.append(entry)
        return entry

    def verify_chain(self) -> bool:
        """Return True iff every entry's digest matches the recomputation.

        INV-LED2: any modification to a prior payload breaks at least
        one later entry's recomputed digest, so this returns False.
        """
        prev = _GENESIS_DIGEST
        for entry in self.entries:
            expected = _compute_digest(prev, entry.payload)
            if entry.prev_digest != prev or entry.digest != expected:
                return False
            prev = entry.digest
        return True

    def head_digest(self) -> str:
        return self.entries[-1].digest if self.entries else _GENESIS_DIGEST

    def to_dict(self) -> dict[str, Any]:
        """Serialise the chain to a JSON-friendly dict."""
        return {
            "schema_version": 1,
            "n_entries": len(self.entries),
            "head_digest": self.head_digest(),
            "entries": [
                {
                    "seq": e.seq,
                    "tick": e.tick,
                    "payload": e.payload,
                    "prev_digest": e.prev_digest,
                    "digest": e.digest,
                }
                for e in self.entries
            ],
        }
