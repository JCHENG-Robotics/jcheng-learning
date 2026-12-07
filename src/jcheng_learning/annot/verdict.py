"""Pure verdict helpers for the JCR-MMR-002 QA pipeline.

Kept separate from :mod:`jcheng_learning.annot.qa` so the base test suite can
exercise the decision table without importing av/opencv/torch.
"""

from __future__ import annotations


def drop_near_events(drop_time_s, events, tol0, tol1, fps):
    """True when a brand's disappearance time sits inside an event tolerance."""
    if drop_time_s is None:
        return False
    return any(
        event["frame"] / fps + tol0 <= drop_time_s <= event["frame"] / fps + tol1
        for event in events
    )


def wrist_band(conf, check_conf, advisory_conf):
    """Classify a wrist target confidence: ok / low / unverified."""
    if conf >= check_conf:
        return "ok"
    if conf >= advisory_conf:
        return "low"
    return "unverified"


def classify_verdict(*, events, t_drop, other_near):
    """Return the per-episode QA verdict.

    The wrist camera is the direct pick check, so it decides the OK/low/
    unverified branch; the front shelf-track drop time is a diagnostic
    (``drop_time_in_tol``), not a hard verdict. ``wrist_center_ok`` is the
    close-frame centre-crop brand fallback used when YOLO has no target box.
    ``other_near`` counts other brands whose *timed* disappearance falls inside
    the close-event tolerance; end-window absence alone is not enough (the arm
    occludes the shelf).
    """
    if not events:
        return "NO_GRIPPER_EVENT"
    if t_drop >= 1 and other_near == 0:
        if any(event.get("wrist_ok") or event.get("wrist_center_ok") for event in events):
            return "OK"
        if any(event.get("wrist_low") for event in events):
            return "WRIST_LOW_CONF"
        return "WRIST_UNVERIFIED"
    if t_drop == 0 and other_near >= 1:
        return "LABEL_MISMATCH"
    if t_drop >= 1 and other_near >= 1:
        return "AMBIGUOUS_MULTI"
    return "NOT_PICKED"
