from jcheng_learning.annot.verdict import classify_verdict, drop_near_events, wrist_band

FPS = 25.0
TOL = (-2.0, 2.5)


def event(frame=325, wrist_ok=True, wrist_low=False, wrist_center_ok=False):
    return {"frame": frame, "wrist_ok": wrist_ok, "wrist_low": wrist_low,
            "wrist_center_ok": wrist_center_ok}


def verdict(**kwargs):
    base = dict(events=[event()], t_drop=1, other_near=0)
    base.update(kwargs)
    return classify_verdict(**base)


def test_ok():
    assert verdict() == "OK"


def test_no_event():
    assert verdict(events=[]) == "NO_GRIPPER_EVENT"


def test_ambiguous_requires_another_near_drop():
    assert verdict(other_near=1) == "AMBIGUOUS_MULTI"


def test_wrist_low_conf_is_advisory():
    assert verdict(events=[event(wrist_ok=False, wrist_low=True)]) == "WRIST_LOW_CONF"


def test_wrist_unverified():
    assert verdict(events=[event(wrist_ok=False)]) == "WRIST_UNVERIFIED"


def test_wrist_center_fallback_ok():
    assert verdict(events=[event(wrist_ok=False, wrist_center_ok=True)]) == "OK"


def test_label_mismatch():
    assert verdict(t_drop=0, other_near=1) == "LABEL_MISMATCH"


def test_not_picked():
    assert verdict(t_drop=0) == "NOT_PICKED"


def test_drop_near_events_filters_far_and_missing():
    events = [event()]
    assert drop_near_events(13.0, events, *TOL, FPS) is True
    assert drop_near_events(9.0, events, *TOL, FPS) is False
    assert drop_near_events(None, events, *TOL, FPS) is False


def test_wrist_band_per_brand_threshold():
    assert wrist_band(0.232, 0.2, 0.2) == "ok"       # glass close-up
    assert wrist_band(0.202, 0.2, 0.2) == "ok"       # fanta close-up
    assert wrist_band(0.232, 0.3, 0.2) == "low"      # default threshold
    assert wrist_band(0.0, 0.2, 0.2) == "unverified"  # no detection
    assert wrist_band(0.25, 0.3, 0.2) == "low"

