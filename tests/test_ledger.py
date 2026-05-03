# SPDX-License-Identifier: MIT
"""Falsification battery for EvidenceLedger."""

from __future__ import annotations

from substrate_universe.ledger import EvidenceLedger, LedgerEntry


def test_empty_ledger_head_digest_is_genesis() -> None:
    led = EvidenceLedger()
    assert led.head_digest() == "0" * 64
    assert led.verify_chain() is True


def test_INV_LED1_digest_format() -> None:
    led = EvidenceLedger()
    e = led.append(tick=0, payload={"x": 1.0, "y": "ok"})
    assert isinstance(e, LedgerEntry)
    assert len(e.digest) == 64
    assert e.digest == e.digest.lower()
    int(e.digest, 16)  # parses as hex


def test_chain_consistency_with_three_entries() -> None:
    led = EvidenceLedger()
    led.append(tick=0, payload={"a": 1})
    led.append(tick=1, payload={"a": 2})
    led.append(tick=2, payload={"a": 3})
    assert led.verify_chain() is True
    assert led.entries[1].prev_digest == led.entries[0].digest
    assert led.entries[2].prev_digest == led.entries[1].digest


def test_INV_LED2_tampering_detected() -> None:
    """Mutating any prior payload breaks the chain."""
    led = EvidenceLedger()
    led.append(tick=0, payload={"a": 1})
    led.append(tick=1, payload={"a": 2})
    led.append(tick=2, payload={"a": 3})
    # Tamper with the FIRST entry's payload.
    led.entries[0] = LedgerEntry(
        seq=led.entries[0].seq,
        tick=led.entries[0].tick,
        payload={"a": 999},
        prev_digest=led.entries[0].prev_digest,
        digest=led.entries[0].digest,  # unchanged digest = forgery
    )
    assert led.verify_chain() is False


def test_to_dict_round_trip() -> None:
    led = EvidenceLedger()
    led.append(tick=0, payload={"x": 0.5})
    led.append(tick=1, payload={"x": 0.6})
    d = led.to_dict()
    assert d["schema_version"] == 1
    assert d["n_entries"] == 2
    assert d["head_digest"] == led.head_digest()
    assert len(d["entries"]) == 2
    assert d["entries"][0]["seq"] == 0
    assert d["entries"][1]["prev_digest"] == d["entries"][0]["digest"]


def test_payload_coercion_keeps_digest_stable() -> None:
    """bool → int coercion is idempotent."""
    led_a = EvidenceLedger()
    led_b = EvidenceLedger()
    led_a.append(tick=0, payload={"flag": True, "x": 1.0})
    led_b.append(tick=0, payload={"flag": 1, "x": 1.0})
    assert led_a.head_digest() == led_b.head_digest()


def test_determinism_same_payloads_same_digest() -> None:
    a = EvidenceLedger()
    b = EvidenceLedger()
    for tick in range(10):
        a.append(tick=tick, payload={"k": float(tick)})
        b.append(tick=tick, payload={"k": float(tick)})
    assert a.head_digest() == b.head_digest()
