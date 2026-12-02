# Observation-bound refill envelope (R8b)

> Status: offline model. It does not load a model, publish, subscribe or touch
> a device. The schema is local to `jcheng-learning`; it is not a
> `jcheng-interfaces` contract.

## 1. Envelope

`RefillEnvelope` wraps an `IntentProposal` with the identity the system needs:

| Field | Meaning |
|---|---|
| `observation_id` | stable for one observation snapshot; all chunks from that snapshot share it |
| `event_generation` | increments when a new observation arrives; a new generation needs a new observation id |
| `observation_stamp_ns` | the proposal's observation time |
| `horizon_ms` | validity window from the observation stamp |
| `steps` / `step_interval_ns` | chunk shape |
| `positions` | absolute joint rows, same order as the proposal |
| `continuous_refill` | true means "replace the unconsumed future" |

`from_proposal()` copies the proposal's rows and identity; `to_dict()` /
`from_dict()` are the wire shape for the offline loopback and for a future
contract proposal.

## 2. Producer rules

`RefillProducer` assigns generations:

- same `observation_id` and same stamp → same generation;
- new `observation_id` and new stamp → generation + 1;
- same id with a different stamp → error (one observation has one stamp);
- new id with the same stamp → error (ambiguous observation boundary).

The producer does not know whether the system consumed a chunk; it only
assigns identity and the horizon. The system decides accept/replace/reject.

## 3. ACK reconciliation

`RefillAck` carries `observation_id`, `event_generation`, `accepted_steps`,
`replaced_steps` and a reason code. `reconcile()` rejects:

- an ACK from an older generation (`REFILL_ACK_STALE`);
- a foreign observation id or generation (`REFILL_ACK_MISMATCH`);
- `accepted_steps`/`replaced_steps` larger than the sent chunk
  (`REFILL_ACK_OVER_ACCEPTED`).

The accepted count must come from the system's actual acceptance, not from
echoing the request. The executed-step reconciliation is done with the
streaming executor's `applied_segment`/terminal report in R8d.

## 4. Relationship to the system model

- `jcheng-system` R8a `refill.py` owns the accept/replace/reject state machine.
- This module owns producer identity and ACK checking; it does not import the
  system package.
- The two models share the field names above. The loopback test (R8d) will
  feed one into the other through dictionaries, not imports.

## 5. Non-goals

- No model inference, DDS, hardware or lease.
- No C5 contract change until the loopback and a second consumer exist.
- No replacement of the existing `SkillIntent` fields; this is additive.
