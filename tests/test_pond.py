import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maapetit.agent.pond import next_heading, walk


def mask(points):
    image = np.zeros((720, 1280), np.uint8)
    cv2.polylines(image, [np.array(points, np.int32)], False, 255, 12)
    return image


def test_follow_outgoing_line_not_hair():
    image = mask([(640, 720), (640, 455), (710, 455), (710, 405), (820, 405)])
    cv2.circle(image, (640, 330), 26, 255, -1)
    heading = next_heading(image, (0, -1))
    assert heading and heading[0] > 0.75


@pytest.mark.parametrize("direction", [(0, 1), (0, -1), (1, 0), (-1, 0)])
def test_preserve_heading(direction):
    x, y = direction
    image = mask([(640-500*x, 450-500*y), (640+500*x, 450+500*y)])
    assert next_heading(image, direction) == pytest.approx(direction, abs=0.02)


def test_bridge_only_when_line_resumes():
    image = mask([(0, 450), (540, 450)])
    assert next_heading(image, (1, 0)) is None
    cv2.line(image, (950, 450), (1250, 450), 255, 12)
    assert next_heading(image, (1, 0)) == (1, 0)


def test_release_both_keys_on_stop():
    from unittest.mock import Mock, patch
    adapter = Mock()
    adapter.bindings.get.side_effect = lambda name: name
    adapter.wait.side_effect = InterruptedError
    with patch("maapetit.agent.action.tree_chopping._release_binding") as release:
        with pytest.raises(InterruptedError):
            walk(adapter, (0.7, -0.7))
        assert [call.args[1] for call in release.call_args_list] == ["forward", "right"]


def test_task_registration():
    root = Path(__file__).resolve().parents[1]
    tasks = json.loads((root / "tasks/Fishing.json").read_text(encoding="utf8"))
    task = next(t for t in tasks["task"] if t["name"] == "pond_loop")
    pipeline = json.loads((root / "resource/pipeline/common.json").read_text(encoding="utf8"))
    assert pipeline[task["entry"]]["custom_action_param"]["pond_loop"]
    for name in task["option"]:
        assert task["entry"] in str(tasks["option"][name])


def test_reverse_after_confirmed_gap(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    image = mask([(0, 450), (640, 450)])
    monkeypatch.setattr(pond, "detect_route_line", lambda frame: image)
    monkeypatch.setattr(pond, "pond_fish", lambda frame: [])
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    patrol = pond.PondPatrol((1, 0), steps=10, closed=False)
    frame = np.zeros((720, 1280, 3), np.uint8)
    rt, adapter = Mock(), Mock()
    for _ in range(2):
        patrol.advance(rt, adapter, frame, 0)
    move.assert_not_called()
    patrol.advance(rt, adapter, frame, 0)
    assert patrol.heading[0] < -0.9
    move.assert_called_once()

def test_shaded_exit_below_tree():
    from maapetit.agent.pond import lower_exit

    frame = np.zeros((720, 1280, 3), np.uint8)
    assert lower_exit(frame) is None
    frame[664:, 608:625] = (165, 135, 97)
    direction = lower_exit(frame)
    assert direction and direction[1] > 0.95 and direction[0] < 0


@pytest.mark.parametrize("side", [-1, 1])
def test_turn_to_water_and_keep_travel_direction(side):
    from maapetit.agent.pond import rotate_heading, water_turn

    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[150:640, 720:1080] = (93, 68, 16)
    if side < 0:
        frame = cv2.flip(frame, 1)
    turn = water_turn(frame, (0, -1))
    assert turn == side * 90
    assert rotate_heading((0, -1), turn) == pytest.approx((-side, 0), abs=0.001)
    assert water_turn(frame, (0, 1)) == turn


def test_run_stops_before_releasing_travel_key():
    from unittest.mock import Mock, patch

    adapter = Mock()
    adapter.bindings.get.side_effect = lambda name: name
    with patch("maapetit.agent.action.tree_chopping._release_binding") as release:
        walk(adapter, (1, 0), run=True)
        assert [c.args[0] for c in adapter._down.call_args_list] == ["right", "sprint"]
        assert [c.args[1] for c in release.call_args_list] == ["sprint", "right"]


def test_quick_hook_clicks_before_other_checks():
    from unittest.mock import Mock
    from maapetit.agent.fishing_shared import BiteDetected, wait_for_bite

    runtime = Mock(stopped=False)
    adapter, vision, detector = Mock(), Mock(), Mock()
    result = wait_for_bite(runtime, adapter, vision, detector, Mock(),
                           initial_frame=None, bite_timeout=8, quick_hook=True)
    assert isinstance(result, BiteDetected)
    adapter.click_mouse.assert_called_once_with(0, seconds=0.035)
    detector.detect.assert_not_called()
    runtime.sleep.assert_not_called()


def test_closed_route_never_reverses_at_cover(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    image = mask([(0, 450), (640, 450)])
    monkeypatch.setattr(pond, "detect_route_line", lambda frame: image)
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    monkeypatch.setattr(pond, "pond_fish", lambda frame: [])
    patrol = pond.PondPatrol((1, 0), steps=10)
    runtime, adapter = Mock(), Mock()
    for i in range(11):
        frame = np.full((720, 1280, 3), 80*(i % 2), np.uint8)
        patrol.advance(runtime, adapter, frame, 0)
    assert move.call_count == 6
    assert all(c.args[1] == (1, 0) for c in move.call_args_list)
    assert patrol.lost == 5


def test_start_with_both_exits_below_feet(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    image = mask([(0, 505), (1280, 505)])
    monkeypatch.setattr(pond, "detect_route_line", lambda frame: image)
    monkeypatch.setattr(pond, "pond_fish", lambda frame: [])
    monkeypatch.setattr(pond, "walk", Mock())
    patrol = pond.PondPatrol()
    patrol.advance(Mock(), Mock(), np.zeros((720, 1280, 3), np.uint8), 0)
    assert patrol.steps == 1
    assert patrol.heading[0] > 0.7


def test_shaded_cyan_ridge_needs_soil():
    from maapetit.agent.pond import shaded_rail

    hsv = np.zeros((720, 1280, 3), np.uint8)
    hsv[:] = (65, 210, 130)
    hsv[445:545, :] = (10, 68, 60)
    hsv[488:501, :] = (95, 124, 154)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    result = next_heading(shaded_rail(frame), (1, 0))
    assert result and result[0] > 0.8
    hsv[445:545, :] = (95, 124, 154)
    assert next_heading(shaded_rail(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)), (1, 0)) is None


def test_second_miss_enables_retry_only_for_nearby_similar_fish():
    from maapetit.agent.pond import PondPatrol, FishShadow
    from dataclasses import replace

    fish = FishShadow(680, 300, 850, 0.9, (650, 270, 50, 50), 160)
    patrol = PondPatrol(target=fish)
    patrol.missed()
    assert not patrol.rapid
    patrol.missed()
    assert patrol.rapid
    assert patrol.matches(replace(fish, cx=701))
    assert not patrol.matches(replace(fish, cx=900))
    assert not patrol.matches(replace(fish, is_gold=True))
    patrol.reset_target()
    assert not patrol.rapid


def test_single_frame_strike_on_retry():
    from unittest.mock import Mock
    from maapetit.agent.fishing_shared import BiteDetected, wait_for_bite

    runtime = Mock(stopped=False)
    adapter, vision, detector, food = Mock(), Mock(), Mock(), Mock()
    detector.detect.return_value = None
    from maapetit.agent.fishing_vision import FishingVision
    from pathlib import Path

    vision = FishingVision()
    frame = np.zeros((720, 1280, 3), np.uint8)
    icon = cv2.imread(str(Path(__file__).resolve().parents[1] / "resource/image/fishing/bite_icon.png"))
    pulse = frame.copy()
    h, w = icon.shape[:2]
    pulse[180:180+h, 610:610+w] = icon
    runtime.capture.side_effect = [frame, frame, pulse, frame]
    result = wait_for_bite(runtime, adapter, vision, detector, food, initial_frame=None,
                           bite_timeout=8, quick_hook=True, rapid_hook=True)
    assert isinstance(result, BiteDetected)
    assert runtime.capture.call_count == 3
    adapter.click_mouse.assert_called_once_with(0, seconds=0.035)
    runtime.sleep.assert_not_called()


def test_rapid_scan_with_many_moving_highlights():
    from maapetit.agent.fishing_shared import _RapidBiteScan
    from maapetit.agent.fishing_vision import FishingVision

    vision = FishingVision()
    scan = _RapidBiteScan()
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert scan.detect(vision, frame, 0.0) is None
    for x in range(100, 1150, 30):
        frame[300:306, x:x+6] = (90, 205, 243)
    assert scan.detect(vision, frame, 0.05) is None
    for scale, icon in vision._bite_templates:
        pulse = frame.copy()
        h, w = icon.shape[:2]
        pulse[180:180+h, 610:610+w] = icon
        assert scan.detect(vision, pulse, 0.1) is not None, scale


def test_pond_lighting_tracks_server_time_and_restores_previous(monkeypatch):
    from maapetit.agent import pond, tree_chopping_line as light

    previous = light.current_line_light()
    patrol = pond.PondPatrol(sunrise=6, sunset=18)
    observed = []
    frame = np.zeros((720, 1280, 3), np.uint8)

    def read_mask(frame):
        observed.append(light.current_line_light())
        return mask([(640, 450), (640, 100)])

    monkeypatch.setattr(pond, "detect_route_line", read_mask)
    for hour in (12, 18.75, 23):
        monkeypatch.setattr(light, "game_hour_now", lambda: hour)
        patrol.read_line(frame)
        assert light.current_line_light() is previous
        assert observed[-1] == light.line_light(hour, 6, 18)
    assert observed[1].dusk and not observed[0].dusk


def test_bite_timing_excludes_button_hold_from_sampling_rate(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import fishing_shared as shared

    hud = Mock()
    monkeypatch.setattr(shared, "debug_hud", hud)
    timing = shared._BiteTiming(True, 0)
    timing.record(0, .010, .012)
    timing.record(.015, .025, .030)
    timing.report(Mock(), .030, .035)
    data = hud.update_fishing.call_args.kwargs["bite"]
    assert data["samples_per_s"] == pytest.approx(2 / .030)
    assert data["capture_ms"] == pytest.approx(10)
    assert data["detect_ms"] == pytest.approx(3.5)
    assert data["click_ms"] == pytest.approx(35)
    timing.report(Mock(), .04)
    assert not hud.update_fishing.call_args.kwargs["bite"]["hit"]


def test_green_pond_at_dawn_excludes_grass():
    from maapetit.agent.pond import water_turn

    frame = np.full((720, 1280, 3), (45, 135, 72), np.uint8)
    assert water_turn(frame, (0, 1)) == 0
    frame[150:640, 760:1080] = (72, 103, 48)
    assert water_turn(frame, (0, 1)) == 90
    assert water_turn(frame, (0, -1)) == 90


@pytest.mark.parametrize("covered", [False, True])
def test_visible_fish_before_camera_turn_even_if_one_frame_misses(monkeypatch, covered):
    from unittest.mock import Mock
    from maapetit.agent import pond

    frame = np.zeros((720, 1280, 3), np.uint8)
    patrol = pond.PondPatrol((0, 1), steps=7)
    monkeypatch.setattr(patrol, "read_line", lambda f: (frame[:, :, 0], None if covered else (0, 1), False))
    fish = pond.FishShadow(921, 387, 3546, .88, (869, 356, 104, 62), 283, False, "ai_fish")
    monkeypatch.setattr(pond, "pond_fish", Mock(side_effect=[[fish], [], [fish], [fish]]))
    monkeypatch.setattr(pond, "water_turn", Mock(side_effect=AssertionError))
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    rt = Mock(stopped=False)
    rt.capture.return_value = frame
    assert patrol.advance(rt, Mock(), frame, 0) == fish
    assert move.call_count == 1 and move.call_args.kwargs["face_only"]
    assert move.call_args.args[1][0] > .9


@pytest.mark.parametrize("auto,success,stopped,fallback", [
    (True, True, False, False), (True, False, False, True),
    (True, False, True, False), (False, False, False, True),
])
def test_pitch_startup(auto, success, stopped, fallback):
    from unittest.mock import Mock, patch
    from maapetit.agent.pond import prepare_pitch

    runtime = Mock(stopped=False)
    with patch("maapetit.agent.navigation.pitch_control.PitchController.from_runtime") as bind, \
            patch("maapetit.agent.action.tree_chopping._pitch_to_top_down") as fixed:
        def calibrate(goal):
            assert goal == 0
            runtime.stopped = stopped
            return Mock(succeeded=success, elapsed_s=1.25)
        bind.return_value.set_pitch.side_effect = calibrate
        bind.return_value.calibration = None
        assert prepare_pitch(runtime, Mock(), auto=auto) == (not stopped)
        assert bind.called == auto
        assert fixed.called == fallback


def test_distant_fish_slows_patrol_but_cannot_be_cast_at_closest_point(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    frame = np.zeros((720, 1280, 3), np.uint8)
    hit = Mock(cx=1086, cy=405.5, area_px=3095, confidence=.91, box=(1044, 372, 84, 67),
               dist_to_player=446, is_gold=False)
    detector = Mock()
    detector.detect.return_value = [hit]
    monkeypatch.setattr(pond, "get_fish_detector", lambda: detector)
    fish, = pond.pond_fish(frame)
    assert not pond.ready_to_cast(fish, (1, 0))
    assert not pond.ready_to_cast(fish, (0, 1))
    assert pond.water_turn(frame, (0, 1), fish) == 90
    assert pond.water_turn(frame, (1, 0), fish) == 0
    patrol = pond.PondPatrol((1, 0), steps=8, straight=4)
    monkeypatch.setattr(patrol, "read_line", lambda f: (frame[:, :, 0], (1, 0), False))
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    rt = Mock(stopped=False)
    assert patrol.advance(rt, Mock(), frame, 0) is None
    assert not move.call_args.kwargs["run"]
    rt.capture.assert_not_called()


def test_sunlit_water_but_not_yellow_green_bank():
    from maapetit.agent.pond import water_turn

    frame = np.full((720, 1280, 3), (48, 130, 74), np.uint8)
    frame[150:640, 760:1080] = (60, 107, 50)
    assert water_turn(frame, (0, 1)) == 90
    frame[150:640, 760:1080] = (48, 130, 74)
    assert water_turn(frame, (0, 1)) == 0


@pytest.mark.parametrize("bank,cx,dx", [("left", 300, -260), ("right", 980, 260), ("down", 640, 0)])
def test_missing_reticle_pulls_to_current_bank_and_stops_at_red(bank, cx, dx):
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from maapetit.agent import coastal_vision as cv, fishing_vision as fv
    from maapetit.agent.pond import cancel_bank

    frame = np.full((720, 1280, 3), (93, 68, 16), np.uint8)
    frame[510:660, cx-100:cx+100] = (52, 140, 77)
    assert cancel_bank(frame) == bank
    rt = Mock(stopped=False, capture_vertical_scale=1.0)
    rt.capture.return_value = frame
    rt.find_text.return_value = None
    red = cv.CastReticle("red", cx, 570, .2, .65, 0, 500)
    vision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda f: True)
    with (
        patch.object(cv, "detect_runtime_reticle", side_effect=[None] * 6 + [red]),
        patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
        patch.object(fv, "set_left_hold", return_value=True) as hold,
    ):
        result = cv.aim_and_cast_reticle(
            rt, Mock(), Mock(), vision, mode="strict", cancel_direction=cancel_bank,
            verify_fish_before_release=True,
        )
    assert result.status == "cancelled" and result.cancel_reason == "no_reticle"
    assert move.call_count == 1 and move.call_args.args[1] == dx
    assert [c.args[1] for c in hold.call_args_list] == [True, False]


def test_missing_reticle_reorients_once_then_reacquires(monkeypatch):
    from unittest.mock import Mock, patch
    from maapetit.agent import pond

    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[150:640, 720:1080] = (93, 68, 16)
    fish = pond.FishShadow(850, 350, 800, .90, (830, 340, 40, 20), 222, False, "ai_fish")
    patrol = pond.PondPatrol(steps=8, last_camera=8, attempts=1, target=fish)
    monkeypatch.setattr(patrol, "read_line", lambda f: (frame[:, :, 0], patrol.heading, False))
    monkeypatch.setattr(pond, "pond_fish", lambda f: [fish])
    rt, adapter = Mock(stopped=False), Mock()
    rt.capture.return_value = frame
    patrol.aim_cancelled("timeout")
    assert not patrol.retry_view
    patrol.aim_cancelled("no_reticle")
    with patch("maapetit.agent.action.tree_chopping_line_route._drag_yaw") as drag, patch.object(pond, "walk") as walk:
        assert patrol.advance(rt, adapter, frame, 0) is None
        assert drag.call_count == 1 and drag.call_args.args[2] > 0
        assert patrol.target is None and patrol.attempts == 1
        walk.assert_not_called()
        assert patrol.advance(rt, adapter, frame, 0) == fish
        assert walk.call_args.kwargs["face_only"]
        patrol.aim_cancelled("no_reticle")
        assert not patrol.retry_view
        assert patrol.attempts == 2


def test_empty_drop_checks_dark_water_and_keeps_weak_fish(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    model = Mock(ready=True)
    monkeypatch.setattr(pond, "get_fish_detector", lambda: model)
    frame = np.full((720, 1280, 3), 60, np.uint8)
    assert not pond.empty_drop(frame, (600, 260))
    frame[:, ::2] = 90
    distant = Mock(box=(100, 250, 38, 20))
    nearby = Mock(box=(685, 245, 70, 30))
    model.detect.side_effect = [[distant], [nearby], [], []]
    assert not pond.empty_drop(frame, (600, 260))
    assert pond.empty_drop(frame, (600, 260))
    model.ready = False
    assert not pond.empty_drop(frame, (600, 260))


def test_pond_escape_requires_three_fresh_checks_and_resets():
    from concurrent.futures import Future
    from unittest.mock import Mock
    from maapetit.agent.pond import PondEscapeWatch

    pool = Mock()
    pool.submit.side_effect = lambda *args: Future()
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert not PondEscapeWatch(None, pool).check(frame, 12, 0)
    watch = PondEscapeWatch((758, 226), pool)
    assert not watch.check(frame, 1.7, 0)
    pool.submit.assert_not_called()
    assert not watch.check(frame, 4.0, 0)
    assert not watch.check(frame, 4.3, 0)
    assert pool.submit.call_count == 1
    watch.pending.set_result(True)
    assert not watch.check(frame, 4.5, 0)
    assert watch.misses == 1
    watch.pending.set_result(False)
    assert not watch.check(frame, 5.0, 0)
    assert watch.misses == 0
    watch.reset()
    assert watch.pending is None
    for i in range(3):
        now = 9.0 + i * .75
        assert not watch.check(frame, now, 0)
        watch.pending.set_result(True)
        assert watch.check(frame, now + .1, 0) == (i == 2)


def test_sprint_requires_line_beyond_bend():
    from maapetit.agent.pond import clear_runway

    assert clear_runway(mask([(640, 450), (1000, 450)]), (1, 0))
    assert not clear_runway(mask([(640, 450), (810, 450), (810, 100)]), (1, 0))
    assert not clear_runway(mask([(640, 450), (760, 450)]), (1, 0))


def test_clear_drop_retracts_within_three_seconds():
    from concurrent.futures import Future
    from unittest.mock import Mock
    from maapetit.agent.pond import PondEscapeWatch

    pool = Mock()
    pool.submit.side_effect = lambda *args: Future()
    frame = np.zeros((720, 1280, 3), np.uint8)
    watch = PondEscapeWatch((640, 300), pool)
    for i in range(3):
        t = 1.8 + .35 * i
        assert not watch.check(frame, t, 0)
        watch.pending.set_result(True)
        assert watch.check(frame, t + .1, 0) == (i == 2)


def test_startup_approach_needs_clear_ground():
    from maapetit.agent.pond import approach_line

    frame = np.full((720, 1280, 3), (48, 130, 74), np.uint8)
    stripe = mask([(860, 180), (860, 650)])
    approach = approach_line(frame, stripe)
    assert approach and approach[0][0] > .99
    assert approach_line(frame, mask([(640, 180), (640, 650)])) is None
    frame[:, 710:790] = (93, 68, 16)
    assert approach_line(frame, stripe) is None
    assert approach_line(frame, np.zeros_like(stripe)) is None


def test_empty_path_sprints_and_fish_slowdown_survives_one_miss(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    patrol = pond.PondPatrol((1, 0), steps=10)
    frame = np.zeros((720, 1280, 3), np.uint8)
    stripe = mask([(640, 450), (1020, 450)])
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, (1, 0), False))
    fish = pond.FishShadow(1020, 420, 700, .88, (1001, 405, 38, 30), 380, False, "ai_fish")
    monkeypatch.setattr(pond, "pond_fish", Mock(side_effect=[[], [fish], [], []]))
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    for _ in range(4):
        patrol.previous_scene = None
        patrol.advance(Mock(stopped=False), Mock(), frame, 0)
    assert [c.kwargs["run"] for c in move.call_args_list] == [True, False, False, True]
    assert move.call_args_list[1].kwargs["short"]


@pytest.mark.parametrize("brightness", [140, 230])
def test_sand_marker_requires_incoming_stripe_and_alignment(brightness):
    from maapetit.agent.pond import marker_distance

    hsv = np.zeros((720, 1280, 3), np.uint8)
    hsv[570:640, 590:690] = (22, 145, brightness)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert marker_distance(frame, (0, 1)) is None
    frame[460:566, 630:650] = 185
    assert marker_distance(frame, (0, 1)) == pytest.approx(155, abs=1)
    assert marker_distance(frame, (0, -1)) is None
    assert marker_distance(frame, (1, 0)) is None
    frame[570:640:6] = 0
    assert marker_distance(frame, (0, 1)) is None


def test_marked_route_requires_confirmation_before_turning(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[570:640, 590:690] = (90, 190, 230)
    frame[460:566, 630:650] = 185
    patrol = pond.PondPatrol((0, 1), steps=10, closed=False, marked=True)
    runtime = Mock(stopped=False)
    runtime.capture.side_effect = [np.zeros_like(frame), frame]
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    monkeypatch.setattr(pond, "pond_fish", lambda f: [])
    monkeypatch.setattr(patrol, "read_line", lambda f: (mask([(0, 660), (1280, 660)]), (1, 0), False))
    patrol.advance(runtime, Mock(), frame, 0)
    move.assert_not_called()
    patrol.advance(runtime, Mock(), frame, 0)
    assert patrol.heading == (0, -1)
    move.assert_called_once()
    patrol.advance(runtime, Mock(), np.zeros_like(frame), 0)
    assert move.call_count == 1


def test_return_to_visible_line_after_departure(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    patrol = pond.PondPatrol(steps=42, lost=4, probes=6, attempts=2)
    frame = np.full((720, 1280, 3), (48, 130, 74), np.uint8)
    stripe = mask([(1120, 180), (1120, 650)])
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, None, False))
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    patrol.advance(Mock(stopped=False), Mock(), frame, 0)
    assert move.call_args.args[1][0] > .99
    assert patrol.heading == (0, -1)
    assert patrol.attempts == patrol.probes == patrol.lost == 0
    assert patrol.approach_steps == 1


def test_cast_limit_is_checked_again_after_turn(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    fish = pond.FishShadow(640, 150, 700, .90, (620, 135, 40, 30), 300)
    assert pond.ready_to_cast(fish, (0, -1))
    far = pond.FishShadow(640, 149, 700, .90, (620, 134, 40, 30), 301)
    assert not pond.ready_to_cast(far, (0, -1))
    patrol = pond.PondPatrol(steps=8)
    frame = np.zeros((720, 1280, 3), np.uint8)
    stripe = mask([(640, 0), (640, 720)])
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, (0, -1), False))
    monkeypatch.setattr(pond, "pond_fish", Mock(side_effect=[[fish], [fish], [far]]))
    monkeypatch.setattr(pond, "walk", Mock())
    runtime = Mock(stopped=False)
    runtime.capture.return_value = frame
    assert patrol.advance(runtime, Mock(), frame, 0) is None
    assert patrol.target is None


def test_balanced_water_keeps_view_with_fish_on_one_side():
    from maapetit.agent import pond

    frame = np.full((720, 1280, 3), (93, 68, 16), np.uint8)
    fish = pond.FishShadow(910, 450, 700, .90, (890, 435, 40, 30), 270)
    assert pond.water_turn(frame, (0, -1), fish) == 0


def test_overshot_bend_needs_two_distinct_exits():
    incoming = mask([(0, 450), (580, 450)])
    assert next_heading(incoming, (0.99, -0.17)) is None
    bend = mask([(0, 450), (580, 450), (610, 719)])
    direction = next_heading(bend, (0.99, -0.17))
    assert direction and direction[1] > 0.9


def test_dim_white_lower_exit_with_brown_soil():
    from maapetit.agent.pond import shaded_rail

    hsv = np.zeros((720, 1280, 3), np.uint8)
    hsv[500:, 535:625] = (18, 165, 120)
    hsv[500:, 570:590] = (37, 32, 168)
    rail = shaded_rail(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    assert np.count_nonzero(rail[550:680, 570:590]) > 1800
    hsv[500:, 535:570] = hsv[500:, 590:625] = (58, 208, 120)
    grass = shaded_rail(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    assert not np.any(grass[550:680, 570:590])


def test_small_lateral_offset_keeps_forward_motion(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    frame = np.full((720, 1280, 3), (48, 130, 74), np.uint8)
    stripe = mask([(730, 120), (730, 680)])
    patrol = pond.PondPatrol(steps=9, straight=3)
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, (0.6, -0.8), False))
    monkeypatch.setattr(pond, "pond_fish", lambda f: [])
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    patrol.advance(Mock(stopped=False), Mock(), frame, 0)
    assert patrol.steps == 10 and patrol.approach_steps == 0
    assert move.call_args.args[1] == (0.6, -0.8)
    assert not move.call_args.kwargs["run"]


def test_extend_stride_only_on_clear_straight_without_approaching_fish(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    frame = np.zeros((720, 1280, 3), np.uint8)
    stripe = mask([(640, 450), (1100, 450)])
    bend = mask([(640, 450), (915, 450), (915, 180)])
    assert pond.clear_runway(bend, (1, 0))
    assert not pond.clear_runway(bend, (1, 0), extended=True)
    patrol = pond.PondPatrol((1, 0), steps=9, straight=3)
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, (1, 0), False))
    far = pond.FishShadow(1150, 320, 800, .90, (1130, 310, 40, 20), 526)
    monkeypatch.setattr(pond, "pond_fish", Mock(side_effect=[[], [far]]))
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    for _ in range(2):
        patrol.previous_scene = None
        patrol.advance(Mock(stopped=False), Mock(), frame, 0)
    assert [call.kwargs["extended"] for call in move.call_args_list] == [True, False]


def test_invalid_cast_moves_on_but_keeps_other_candidates(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    bad = pond.FishShadow(830, 300, 800, .90, (810, 290, 40, 20), 242)
    other = pond.FishShadow(500, 265, 800, .85, (480, 255, 40, 20), 232)
    patrol = pond.PondPatrol(steps=4, attempts=1, target=bad)
    patrol.aim_cancelled("out_of_range")
    assert patrol.skipped == bad
    frame = np.zeros((720, 1280, 3), np.uint8)
    stripe = mask([(640, 0), (640, 720)])
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, (0, -1), False))
    monkeypatch.setattr(pond, "pond_fish", lambda f: [bad, other])
    monkeypatch.setattr(pond, "walk", Mock())
    rt = Mock(stopped=False)
    rt.capture.return_value = frame
    assert patrol.advance(rt, Mock(), frame, 0) == other
    assert patrol.skipped is None


def test_prefer_centered_fish_unless_retrying_same_fish():
    from maapetit.agent import pond

    side = pond.FishShadow(900, 395, 800, .9, (880, 385, 40, 20), 266)
    center = pond.FishShadow(640, 205, 800, .9, (620, 195, 40, 20), 245)
    patrol = pond.PondPatrol()
    assert patrol.target_rank(center) < patrol.target_rank(side)
    patrol.target = side
    patrol.missed()
    patrol.missed()
    assert patrol.target_rank(side) < patrol.target_rank(center)


def test_two_cancelled_aims_move_three_steps_before_next_scan(monkeypatch):
    from unittest.mock import Mock
    from maapetit.agent import pond

    fish = pond.FishShadow(740, 250, 800, .9, (720, 240, 40, 20), 224)
    patrol = pond.PondPatrol(steps=8, target=fish)
    patrol.aim_cancelled("timeout")
    patrol.steps += 1
    patrol.target = fish
    patrol.aim_cancelled("no_reticle")
    assert not patrol.retry_view
    assert patrol.resume_aim_step == 12
    frame = np.zeros((720, 1280, 3), np.uint8)
    stripe = mask([(640, 0), (640, 720)])
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, (0, -1), False))
    scan = Mock(return_value=[fish])
    monkeypatch.setattr(pond, "pond_fish", scan)
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    rt = Mock(stopped=False)
    rt.capture.return_value = frame
    for _ in range(3):
        patrol.previous_scene = None
        assert patrol.advance(rt, Mock(), frame, 0) is None
        assert not move.call_args.kwargs["run"]
    scan.assert_not_called()
    assert patrol.advance(rt, Mock(), frame, 0) == fish


@pytest.mark.parametrize("sign", [-1, 1])
def test_cross_leafy_gap_without_chasing_entry(monkeypatch, sign):
    from unittest.mock import Mock
    from maapetit.agent import pond

    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 606:995] = (20, 130, 50)
    frame[:, 606:995:3] = (10, 63, 32)
    stripe = mask([(0, 505), (605, 505)]) | mask([(995, 505), (1279, 505)])
    patrol = pond.PondPatrol((sign, 0), steps=18)
    move = Mock()
    monkeypatch.setattr(pond, "walk", move)
    monkeypatch.setattr(pond, "pond_fish", Mock(side_effect=AssertionError))
    monkeypatch.setattr(patrol, "read_line", lambda f: (stripe, None, False))
    patrol.advance(Mock(), Mock(), frame, 0)
    dx, dy = move.call_args.args[1]
    assert dx*sign > 0.85 and dy > 0
    assert patrol.crossing_steps == 1
    assert pond.canopy_crossing(frame, stripe, (0, -1), starting=True)
    assert pond.canopy_crossing(frame, mask([(0, 505), (605, 505)]), (sign, 0)) is None
    frame[:, 606:995] = (93, 68, 16)
    assert pond.canopy_crossing(frame, stripe, (sign, 0)) is None


def test_oblique_rail_after_facing_water():
    stripe = mask([(383, 140), (691, 650)])
    direction = next_heading(stripe, (.81, -.59))
    assert direction and direction[0] < -.5 and direction[1] < -.5
