"""Typed errors and stable exit codes for the dataset CLI."""

from __future__ import annotations


class JchengError(Exception):
    """Base class for expected, user-facing failures."""

    exit_code = 1


class DatasetError(JchengError):
    """A dataset is malformed, inconsistent or fails a check."""

    exit_code = 1


class UsageError(JchengError):
    """The command line or a required argument is invalid."""

    exit_code = 2


class DependencyError(JchengError):
    """An optional dependency (for example ``lerobot`` or ``av``) is missing."""

    exit_code = 3


class InconclusiveError(JchengError):
    """The input cannot be judged with the available information.

    Inconclusive is never treated as a pass.
    """

    exit_code = 4


class InferenceRefused(JchengError):
    """The inference core refused to produce an intent; fail closed.

    ``reason`` is a stable reason code (see ``inference.models``) so a runtime
    failure can be logged and tested without parsing the message.
    """

    exit_code = 5

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


class EventStreamError(JchengError):
    """A canonical episode event stream failed; fail closed."""

    exit_code = 6


class EventStreamProtocolError(EventStreamError):
    """Sequence gap, conflicting duplicate, or malformed transport payload."""


class EventStreamTransportError(EventStreamError):
    """The remote stream is unreachable or rejected an operation."""


class EventStreamEpisodeMismatch(EventStreamError):
    """The local state or journal belongs to a different episode."""


class EventStreamCursorError(EventStreamError):
    """Local journal and durable state disagree beyond safe recovery."""
