"""Observation-bound refill envelopes (R8b, offline).

The learning side wraps an ``IntentProposal`` with the identity the system
needs to reject stale or cross-observation chunks:

* ``observation_id`` — stable for one observation snapshot;
* ``event_generation`` — increments when a new observation arrives;
* ``horizon_ms`` — validity window from the observation stamp;
* ``continuous_refill`` — the chunk replaces only the unconsumed future.

Nothing here loads a model, publishes or touches a device. ``reconcile`` checks
the system ACK against what was sent; the accepted count is not an echo of the
request.
"""

from __future__ import annotations

import dataclasses
import math

from .inference.models import IntentProposal

REFILL_SCHEMA = 'jcheng.learning.refill-envelope.v1'

OK = 'OK'
REFILL_ACK_STALE = 'REFILL_ACK_STALE'
REFILL_ACK_MISMATCH = 'REFILL_ACK_MISMATCH'
REFILL_ACK_OVER_ACCEPTED = 'REFILL_ACK_OVER_ACCEPTED'


@dataclasses.dataclass(frozen=True)
class RefillEnvelope:
    """One observation-bound chunk sent to the system."""

    observation_id: str
    event_generation: int
    observation_stamp_ns: int
    horizon_ms: int
    steps: int
    step_interval_ns: int
    positions: tuple[tuple[float, ...], ...]
    continuous_refill: bool = False
    schema: str = REFILL_SCHEMA

    def __post_init__(self) -> None:
        if not str(self.observation_id).strip():
            raise ValueError('observation_id is required')
        if int(self.event_generation) < 0:
            raise ValueError('event_generation must be non-negative')
        if int(self.observation_stamp_ns) <= 0:
            raise ValueError('observation_stamp_ns must be positive')
        if int(self.horizon_ms) <= 0:
            raise ValueError('horizon_ms must be positive')
        if int(self.step_interval_ns) <= 0:
            raise ValueError('step_interval_ns must be positive')
        if int(self.steps) < 1:
            raise ValueError('steps must be positive')
        if len(self.positions) != int(self.steps):
            raise ValueError('positions length must equal steps')
        for row in self.positions:
            if not row or not all(math.isfinite(float(value)) for value in row):
                raise ValueError('positions must contain finite non-empty rows')

    @classmethod
    def from_proposal(
        cls,
        proposal: IntentProposal,
        *,
        observation_id: str,
        event_generation: int,
        horizon_ms: int,
        continuous_refill: bool = False,
    ) -> 'RefillEnvelope':
        """Wrap a proposal; the proposal's rows are copied as tuples."""
        return cls(
            observation_id=observation_id,
            event_generation=int(event_generation),
            observation_stamp_ns=int(proposal.observation_timestamp_ns),
            horizon_ms=int(horizon_ms),
            steps=int(proposal.steps),
            step_interval_ns=int(proposal.step_interval_ns),
            positions=tuple(tuple(float(value) for value in row) for row in proposal.positions),
            continuous_refill=bool(continuous_refill),
        )

    def to_dict(self) -> dict:
        return {
            'schema': self.schema,
            'observation_id': self.observation_id,
            'event_generation': int(self.event_generation),
            'observation_stamp_ns': int(self.observation_stamp_ns),
            'horizon_ms': int(self.horizon_ms),
            'steps': int(self.steps),
            'step_interval_ns': int(self.step_interval_ns),
            'positions': [list(row) for row in self.positions],
            'continuous_refill': bool(self.continuous_refill),
        }

    @classmethod
    def from_dict(cls, value: dict) -> 'RefillEnvelope':
        return cls(
            observation_id=str(value['observation_id']),
            event_generation=int(value['event_generation']),
            observation_stamp_ns=int(value['observation_stamp_ns']),
            horizon_ms=int(value['horizon_ms']),
            steps=int(value['steps']),
            step_interval_ns=int(value['step_interval_ns']),
            positions=tuple(
                tuple(float(item) for item in row) for row in value['positions']
            ),
            continuous_refill=bool(value.get('continuous_refill', False)),
            schema=str(value.get('schema', REFILL_SCHEMA)),
        )


class RefillProducer:
    """Assigns an observation id and a monotonic event generation.

    A new ``observation_id`` starts a new generation. Reusing an id with a
    different stamp is rejected: one observation has one stamp and one id.
    """

    def __init__(self, *, horizon_ms: int = 500) -> None:
        if int(horizon_ms) <= 0:
            raise ValueError('horizon_ms must be positive')
        self.horizon_ms = int(horizon_ms)
        self.generation = -1
        self.observation_id = ''
        self.observation_stamp_ns = 0

    def next_envelope(
        self,
        proposal: IntentProposal,
        *,
        observation_id: str,
        continuous_refill: bool = False,
    ) -> RefillEnvelope:
        observation_id = str(observation_id)
        if not observation_id.strip():
            raise ValueError('observation_id is required')
        stamp = int(proposal.observation_timestamp_ns)
        if observation_id == self.observation_id:
            if stamp != self.observation_stamp_ns:
                raise ValueError(
                    'the same observation_id cannot carry a different stamp'
                )
        else:
            if stamp == self.observation_stamp_ns and self.observation_id:
                raise ValueError(
                    'a new observation_id requires a new observation stamp'
                )
            self.generation += 1
            self.observation_id = observation_id
            self.observation_stamp_ns = stamp
        return RefillEnvelope.from_proposal(
            proposal,
            observation_id=self.observation_id,
            event_generation=self.generation,
            horizon_ms=self.horizon_ms,
            continuous_refill=continuous_refill,
        )


@dataclasses.dataclass(frozen=True)
class RefillAck:
    """The system's accepted-subset acknowledgement."""

    observation_id: str
    event_generation: int
    accepted_steps: int
    replaced_steps: int = 0
    reason_code: str = OK

    def __post_init__(self) -> None:
        if int(self.accepted_steps) < 0:
            raise ValueError('accepted_steps must be non-negative')
        if int(self.replaced_steps) < 0:
            raise ValueError('replaced_steps must be non-negative')

    @classmethod
    def from_dict(cls, value: dict) -> 'RefillAck':
        return cls(
            observation_id=str(value['observation_id']),
            event_generation=int(value['event_generation']),
            accepted_steps=int(value.get('accepted_steps', 0)),
            replaced_steps=int(value.get('replaced_steps', 0)),
            reason_code=str(value.get('reason_code', OK)),
        )


@dataclasses.dataclass(frozen=True)
class RefillReport:
    ok: bool
    reason_code: str
    accepted_steps: int
    replaced_steps: int

    def to_dict(self) -> dict:
        return {
            'ok': bool(self.ok),
            'reason_code': self.reason_code,
            'accepted_steps': int(self.accepted_steps),
            'replaced_steps': int(self.replaced_steps),
        }


def reconcile(envelope: RefillEnvelope, ack: RefillAck) -> RefillReport:
    """Check that the ACK belongs to this envelope and does not over-accept."""
    if ack.event_generation < envelope.event_generation:
        return RefillReport(False, REFILL_ACK_STALE, 0, 0)
    if (
        ack.observation_id != envelope.observation_id
        or ack.event_generation != envelope.event_generation
    ):
        return RefillReport(False, REFILL_ACK_MISMATCH, 0, 0)
    if ack.accepted_steps > envelope.steps:
        return RefillReport(False, REFILL_ACK_OVER_ACCEPTED, 0, 0)
    if ack.replaced_steps > envelope.steps:
        return RefillReport(False, REFILL_ACK_OVER_ACCEPTED, 0, 0)
    return RefillReport(
        True,
        ack.reason_code,
        int(ack.accepted_steps),
        int(ack.replaced_steps),
    )
