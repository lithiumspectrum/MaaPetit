"""Patrol-fishing decisions: parameter parsing, spot schedule, step timing, and the task wiring."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from maapetit.agent.action import fishing_line as fl
from maapetit.agent.action import tree_chopping as tc
from maapetit.agent.tree_chopping_line import LineRouteView
from maapetit.agent.tree_chopping_vision import GRID_STEP_Y, PLAYER_TILE_CENTER_XY

ROOT = Path(__file__).resolve().parent.parent
OX = float(PLAYER_TILE_CENTER_XY[0])


def _view(rail_x: float | None, *, ahead_px: float = 200.0) -> LineRouteView:
    return LineRouteView(
        rail_x=rail_x,
        skew_deg=0.0,
        ahead_px=ahead_px,
        behind_px=40.0,
        branches=(),
        end_ahead=False,
        hidden_ahead=False,
        line_px=340,
        under_feet=True,
    )


class ParseConfigTests(unittest.TestCase):
    def test_defaults(self):
        cfg = fl.parse_config({})
        self.assertEqual(cfg.spot_trigger, "shadow")
        self.assertEqual(cfg.spot_casts, 1)
        self.assertEqual(cfg.end_policy, "stop")
        self.assertTrue(cfg.auto_aim)
        self.assertTrue(cfg.auto_eat)
        self.assertAlmostEqual(cfg.spot_interval_px, 3.0 * GRID_STEP_Y)

    def test_ui_strings_are_accepted(self):
        cfg = fl.parse_config(
            {
                "spot_trigger": "distance",
                "spot_interval_tiles": "5",
                "spot_casts": "3",
                "end_policy": "bounce",
                "no_catch_stop_minutes": "10",
                "custom_stop": "true",
                "custom_target_catches": "20",
            }
        )
        self.assertEqual(cfg.spot_trigger, "distance")
        self.assertFalse(cfg.shadow_spots)
        self.assertEqual(cfg.spot_interval_tiles, 5.0)
        self.assertEqual(cfg.spot_casts, 3)
        self.assertEqual(cfg.end_policy, "bounce")

    def test_unknown_values_fall_back(self):
        cfg = fl.parse_config(
            {"spot_trigger": "magic", "end_policy": "fly", "spot_casts": "x", "spot_interval_tiles": "-4"}
        )
        self.assertEqual(cfg.spot_trigger, "shadow")
        self.assertEqual(cfg.end_policy, "stop")
        self.assertEqual(cfg.spot_casts, 1)
        self.assertEqual(cfg.spot_interval_tiles, 1.0)  # clamped from below

    def test_casts_and_interval_are_clamped(self):
        self.assertEqual(fl.parse_config({"spot_casts": "99"}).spot_casts, fl.MAX_SPOT_CATCHES)
        self.assertEqual(fl.parse_config({"spot_casts": "0"}).spot_casts, fl.MIN_SPOT_CATCHES)
        self.assertEqual(
            fl.parse_config({"spot_interval_tiles": "99"}).spot_interval_tiles, fl.MAX_SPOT_INTERVAL_TILES
        )

    def test_trigger_note_matches_mode(self):
        self.assertIn("鱼影", fl.parse_config({}).trigger_note_zh())
        self.assertIn("格", fl.parse_config({"spot_trigger": "distance"}).trigger_note_zh())


class SpotScheduleTests(unittest.TestCase):
    def test_distance_mode_stops_on_travel(self):
        schedule = fl.SpotSchedule(fl.parse_config({"spot_trigger": "distance", "spot_interval_tiles": "2"}))
        interval = 2.0 * GRID_STEP_Y
        schedule.add_travel(interval - 1.0)
        self.assertIsNone(schedule.due(shadow_in_reach=True))
        schedule.add_travel(1.0)
        self.assertEqual(schedule.due(shadow_in_reach=False), "distance")

    def test_shadow_mode_needs_a_shadow(self):
        schedule = fl.SpotSchedule(fl.parse_config({}))
        schedule.add_travel(500.0)
        self.assertIsNone(schedule.due(shadow_in_reach=False))
        self.assertEqual(schedule.due(shadow_in_reach=True), "shadow")

    def test_shadow_mode_keeps_a_gap_between_spots(self):
        schedule = fl.SpotSchedule(fl.parse_config({}))
        schedule.add_travel(fl.SPOT_MIN_GAP_PX - 10.0)
        self.assertIsNone(schedule.due(shadow_in_reach=True))
        schedule.add_travel(20.0)
        self.assertEqual(schedule.due(shadow_in_reach=True), "shadow")

    def test_reset_counts_spots_and_clears_travel(self):
        schedule = fl.SpotSchedule(fl.parse_config({"spot_trigger": "distance"}))
        schedule.add_travel(400.0)
        schedule.reset()
        self.assertEqual(schedule.spots, 1)
        self.assertEqual(schedule.since_px, 0.0)
        self.assertIsNone(schedule.due(shadow_in_reach=True))

    def test_remaining_only_in_distance_mode(self):
        self.assertIsNone(fl.SpotSchedule(fl.parse_config({})).remaining_px())
        schedule = fl.SpotSchedule(fl.parse_config({"spot_trigger": "distance"}))
        schedule.add_travel(GRID_STEP_Y)
        self.assertAlmostEqual(schedule.remaining_px() or 0.0, 2.0 * GRID_STEP_Y)


class StepTimingTests(unittest.TestCase):
    def test_plain_step_when_nothing_close(self):
        dur = fl._step_duration([], ahead_px=400.0, dead_s=0.1, fwd_speed=300.0, walk_step_s=0.3)
        self.assertAlmostEqual(dur, tc.CRUISE_STEP_S)
        self.assertAlmostEqual(
            fl._step_duration([], ahead_px=120.0, dead_s=0.1, fwd_speed=300.0, walk_step_s=0.3), 0.3
        )

    def test_stops_short_of_a_near_target(self):
        near = fl._step_duration([-40.0], ahead_px=400.0, dead_s=0.1, fwd_speed=300.0, walk_step_s=0.3)
        far = fl._step_duration([-160.0], ahead_px=400.0, dead_s=0.1, fwd_speed=300.0, walk_step_s=0.3)
        self.assertLess(near, far)
        self.assertGreaterEqual(near, 0.08)

    def test_step_is_capped_at_cruise(self):
        dur = fl._step_duration([-2000.0], ahead_px=400.0, dead_s=0.1, fwd_speed=300.0, walk_step_s=0.3)
        self.assertLessEqual(dur, 0.62)


class TrimTests(unittest.TestCase):
    def test_no_steer_when_centred(self):
        self.assertEqual(fl._trim_for_rail(_view(OX + 4.0)), (None, 0.0))

    def test_steers_towards_the_line(self):
        side, seconds = fl._trim_for_rail(_view(OX + 40.0))
        self.assertEqual(side, "right")
        self.assertGreater(seconds, 0.0)
        side, _ = fl._trim_for_rail(_view(OX - 40.0))
        self.assertEqual(side, "left")

    def test_no_steer_without_a_rail(self):
        self.assertEqual(fl._trim_for_rail(_view(None)), (None, 0.0))


class TaskWiringTests(unittest.TestCase):
    """The new task must stay loadable: entry node, option i18n keys, docs and interface."""

    def setUp(self):
        self.tasks = json.loads((ROOT / "tasks" / "FishingLine.json").read_text(encoding="utf-8"))
        self.pipeline = json.loads(
            (ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8")
        )
        self.zh = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        self.en = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))

    def test_entry_node_exists_and_calls_the_action(self):
        task = self.tasks["task"][0]
        self.assertEqual(task["entry"], "MaaPetit_FishingLine")
        node = self.pipeline["MaaPetit_FishingLine"]
        self.assertEqual(node["custom_action"], "maapetit.fishing_line")
        self.assertEqual(node["action"], "Custom")

    def test_interface_imports_the_task_file(self):
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertIn("tasks/FishingLine.json", interface["import"])

    def test_every_referenced_i18n_key_exists(self):
        text = json.dumps(self.tasks, ensure_ascii=False)
        keys = set(re.findall(r'"\$([^"]+)"', text))
        self.assertTrue(keys)
        for key in sorted(keys):
            self.assertIn(key, self.zh, f"missing zh key {key}")
            self.assertIn(key, self.en, f"missing en key {key}")

    def test_defaults_match_the_pipeline_node(self):
        task = self.tasks["task"][0]
        options = " ".join(task["option"])
        self.assertIn("FishingLine_SpotTrigger", options)
        self.assertEqual(self.tasks["option"]["FishingLine_SpotTrigger"]["default_case"], "shadow")
        self.assertEqual(self.tasks["option"]["FishingLine_EndPolicy"]["default_case"], "stop")
        self.assertEqual(self.pipeline["MaaPetit_FishingLine"]["custom_action_param"]["spot_trigger"], "shadow")

    def test_docs_exist_in_both_locales(self):
        for loc in ("zh-cn", "en-us"):
            page = ROOT / "docs" / loc / "manual" / "features" / "fishing-line.md"
            self.assertTrue(page.is_file(), f"missing {page}")


if __name__ == "__main__":
    unittest.main()
