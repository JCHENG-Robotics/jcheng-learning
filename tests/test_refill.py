"""R8b observation-bound refill envelope and ACK reconciliation tests."""

from __future__ import annotations

import pytest

from jcheng_learning.inference.models import IntentProposal
from jcheng_learning.refill import (
    REFILL_ACK_MISMATCH,
    REFILL_ACK_OVER_ACCEPTED,
    REFILL_ACK_STALE,
    RefillAck,
    RefillEnvelope,
    RefillProducer,
    reconcile,
)


def _proposal(*, stamp_ns: int = 1_000_000_000, steps: int = 5) -> IntentProposal:
    rows = tuple(
        tuple(0.01 * dim + 0.001 * step for dim in range(7))
        for step in range(steps)
    )
    clamped = tuple(tuple(False for _ in range(7)) for _ in range(steps))
    return IntentProposal(
        artifact_sha256='sha256:' + 'a' * 64,
        profile_id='piper_x',
        profile_version='1.0.0',
        joint_names=tuple(f'joint{i}' for i in range(1, 8)),
        units=('rad',) * 6 + ('m',),
        positions=rows,
        raw_positions=rows,
        clamped=clamped,
        step_interval_ns=33_333_333,
        max_velocity_rad_s=3.0,
        duration_s=steps / 30.0,
        observation_timestamp_ns=stamp_ns,
        created_at_ns=stamp_ns + 1,
    )


def test_producer_reuses_a_generation_for_one_observation():
    producer = RefillProducer()
    first = producer.next_envelope(_proposal(steps=5), observation_id='obs-a')
    second = producer.next_envelope(
        _proposal(steps=3), observation_id='obs-a', continuous_refill=True
    )

    assert first.event_generation == 0
    assert second.event_generation == 0
    assert second.steps == 3
    assert second.continuous_refill is True


def test_producer_increments_the_generation_for_a_new_observation():
    producer = RefillProducer()
    first = producer.next_envelope(_proposal(stamp_ns=1_000_000_000), observation_id='obs-a')
    second = producer.next_envelope(_proposal(stamp_ns=2_000_000_000), observation_id='obs-b')

    assert first.event_generation == 0
    assert second.event_generation == 1


def test_one_observation_id_cannot_change_its_stamp():
    producer = RefillProducer()
    producer.next_envelope(_proposal(stamp_ns=1_000_000_000), observation_id='obs-a')

    with pytest.raises(ValueError, match='different stamp'):
        producer.next_envelope(
            _proposal(stamp_ns=2_000_000_000), observation_id='obs-a'
        )


def test_a_new_observation_id_needs_a_new_stamp():
    producer = RefillProducer()
    producer.next_envelope(_proposal(stamp_ns=1_000_000_000), observation_id='obs-a')

    with pytest.raises(ValueError, match='new observation stamp'):
        producer.next_envelope(
            _proposal(stamp_ns=1_000_000_000), observation_id='obs-b'
        )


def test_envelope_round_trips_through_dict():
    producer = RefillProducer()
    envelope = producer.next_envelope(_proposal(), observation_id='obs-a')

    view = envelope.to_dict()
    restored = RefillEnvelope.from_dict(view)

    assert restored == envelope
    assert view['schema'] == 'jcheng.learning.refill-envelope.v1'
    assert view['positions'] == [list(row) for row in envelope.positions]


def test_envelope_rejects_invalid_fields():
    producer = RefillProducer()
    envelope = producer.next_envelope(_proposal(), observation_id='obs-a')

    with pytest.raises(ValueError):
        RefillEnvelope(
            observation_id='',
            event_generation=0,
            observation_stamp_ns=1,
            horizon_ms=500,
            steps=1,
            step_interval_ns=1,
            positions=((0.0,),),
        )
    with pytest.raises(ValueError, match='positions'):
        RefillEnvelope(
            observation_id='obs',
            event_generation=0,
            observation_stamp_ns=1,
            horizon_ms=500,
            steps=2,
            step_interval_ns=1,
            positions=((0.0,),),
        )
    assert envelope.steps == 5


def test_reconcile_accepts_a_matching_ack():
    producer = RefillProducer()
    envelope = producer.next_envelope(_proposal(steps=5), observation_id='obs-a')

    report = reconcile(
        envelope,
        RefillAck(
            observation_id='obs-a',
            event_generation=0,
            accepted_steps=3,
            replaced_steps=2,
        ),
    )

    assert report.ok is True
    assert report.accepted_steps == 3
    assert report.replaced_steps == 2


def test_reconcile_rejects_a_stale_generation():
    producer = RefillProducer()
    producer.next_envelope(_proposal(stamp_ns=1_000_000_000), observation_id='obs-a')
    envelope = producer.next_envelope(
        _proposal(stamp_ns=2_000_000_000), observation_id='obs-b'
    )

    report = reconcile(
        envelope,
        RefillAck(observation_id='obs-a', event_generation=0, accepted_steps=5),
    )

    assert report.ok is False
    assert report.reason_code == REFILL_ACK_STALE


def test_reconcile_rejects_a_foreign_observation_or_generation():
    producer = RefillProducer()
    envelope = producer.next_envelope(_proposal(), observation_id='obs-a')

    mismatch = reconcile(
        envelope,
        RefillAck(observation_id='obs-b', event_generation=0, accepted_steps=1),
    )
    wrong_generation = reconcile(
        envelope,
        RefillAck(observation_id='obs-a', event_generation=1, accepted_steps=1),
    )

    assert mismatch.reason_code == REFILL_ACK_MISMATCH
    assert wrong_generation.reason_code == REFILL_ACK_MISMATCH


def test_reconcile_rejects_over_acceptance():
    producer = RefillProducer()
    envelope = producer.next_envelope(_proposal(steps=5), observation_id='obs-a')

    report = reconcile(
        envelope,
        RefillAck(observation_id='obs-a', event_generation=0, accepted_steps=6),
    )

    assert report.ok is False
    assert report.reason_code == REFILL_ACK_OVER_ACCEPTED


def test_reconciles_a_system_decision_dict_shape():
    """R8a system decision -> R8b ACK (the loopback seam)."""
    producer = RefillProducer()
    envelope = producer.next_envelope(_proposal(steps=5), observation_id='obs-a')
    decision = {
        'accepted': True,
        'action': 'replace_future',
        'reason_code': 'REFILL_REPLACED',
        'observation_id': 'obs-a',
        'event_generation': 0,
        'accepted_steps': 3,
        'replaced_steps': 2,
    }

    report = reconcile(envelope, RefillAck.from_dict(decision))

    assert report.ok is True
    assert report.accepted_steps == 3
    assert report.replaced_steps == 2
