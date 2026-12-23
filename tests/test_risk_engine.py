import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.risk_engine import AlertLevel, RiskEngine, RiskInputs


def _inputs(**overrides):
    base = dict(
        perclos=0.0,
        perclos_valid=True,
        microsleep_active=False,
        microsleep_duration_s=0.0,
        yawns_in_window=0,
        head_pose_distracted=False,
        head_pose_distracted_duration_s=0.0,
        face_present=True,
    )
    base.update(overrides)
    return RiskInputs(**base)


def test_normal_when_all_clear():
    engine = RiskEngine()
    state = engine.evaluate(_inputs())
    assert state.level == AlertLevel.NORMAL
    assert state.reasons == []


def test_no_face_is_warning_not_normal():
    engine = RiskEngine()
    state = engine.evaluate(_inputs(face_present=False))
    assert state.level == AlertLevel.WARNING
    assert "face not detected" in state.reasons[0]


def test_microsleep_triggers_danger():
    engine = RiskEngine()
    state = engine.evaluate(
        _inputs(microsleep_active=True, microsleep_duration_s=0.8)
    )
    assert state.level == AlertLevel.DANGER
    assert any("microsleep" in r for r in state.reasons)


def test_high_perclos_triggers_danger():
    engine = RiskEngine()
    state = engine.evaluate(_inputs(perclos=0.20))
    assert state.level == AlertLevel.DANGER


def test_elevated_perclos_is_only_warning():
    engine = RiskEngine()
    state = engine.evaluate(_inputs(perclos=0.10))
    assert state.level == AlertLevel.WARNING


def test_sustained_head_turn_is_warning():
    engine = RiskEngine()
    state = engine.evaluate(
        _inputs(head_pose_distracted=True, head_pose_distracted_duration_s=2.0)
    )
    assert state.level == AlertLevel.WARNING


def test_brief_head_turn_below_min_duration_is_ignored():
    engine = RiskEngine()
    state = engine.evaluate(
        _inputs(head_pose_distracted=True, head_pose_distracted_duration_s=0.2)
    )
    assert state.level == AlertLevel.NORMAL


def test_frequent_yawning_is_warning():
    engine = RiskEngine()
    state = engine.evaluate(_inputs(yawns_in_window=3))
    assert state.level == AlertLevel.WARNING


def test_combined_signals_take_the_max_severity():
    engine = RiskEngine()
    state = engine.evaluate(
        _inputs(
            perclos=0.10,  # warning-level alone
            microsleep_active=True,
            microsleep_duration_s=0.9,  # danger-level alone
        )
    )
    assert state.level == AlertLevel.DANGER
    assert len(state.reasons) >= 2


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
