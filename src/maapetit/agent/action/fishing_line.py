"""White-line patrol fishing for player-built fish ponds (人工渔场).

The pond's walkway is laid like the 自动砍树 route: 耕种土路 with the 绿茵场 white line printed along the
middle of every road tile. So the patrol borrows that route's reading and walking:

* `maapetit.agent.tree_chopping_line.observe_line_route` reads the line (rail offset, camera yaw, corners,
  road end) without any tile-color calibration, day and night alike;
* `tree_chopping_line_route`'s walking helpers steer the character back onto the line, line up a corner row
  and turn the camera 90 deg onto the next leg (Z bends are stepped across instead).

What this route does not do is chop: there are no task tiles and no axe here, so the whole 进站/挥斧/拾取
branch of the tree route is absent.

Where the patrol stops is a fishing spot:

* `spot_trigger = "shadow"` (default): a fish shadow shows inside cast range — the same离线 fish detector
  定点自动钓鱼 aims with;
* `spot_trigger = "distance"`: every `spot_interval_tiles` road tiles walked, shadow or not.

At a spot it runs `spot_casts` ordinary stationary casts — the same primitives as 定点自动钓鱼
(`aim_and_cast_reticle`, `wait_for_bite`, `run_reel_loop`, `settle_catch_outcome`) — then puts the camera
back onto the line (aiming turns it) and walks on.

The road end is the end of the patrol: `end_policy = "stop"` finishes the task, `"bounce"` turns 180 deg
and fishes the way back, so a single lane along the pond can be covered both ways.

Fish-收获 records go through `FishingSessionTracker` with the `coastal` stats bucket until the client grows
a dedicated 巡线 label (the report's mode list and labels are hard-coded in `client/src`).
"""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from maa.custom_action import CustomAction

from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_vision import (
    CoastalAdaptiveTracker,
    CoastalVision,
    FishShadow,
    aim_and_cast_reticle,
    detect_fish_shadows,
    detect_runtime_reticle,
    normalize_fish_target_quality,
    select_fish_shadows,
)
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_shared import (
    BiteCancelled,
    BiteDurationReached,
    BiteEarlyDialogue,
    BiteEscaped,
    BiteNetworkFailed,
    BiteNetworkRecovered,
    BiteStamina,
    BiteStopped,
    BiteTimeout,
    CastCaught,
    CastConfirmStamina,
    CastConfirmStopped,
    CastUnconfirmed,
    FallbackEatBlocked,
    FallbackEatRecovered,
    FallbackEatStopped,
    FishingModeConfig,
    FishingRuntimeHooks,
    check_network_guard,
    confirm_cast_entered,
    make_overlay_dismisser,
    make_reel_network_checker,
    settle_catch_outcome,
    try_fallback_eat,
    wait_for_bite,
)
from maapetit.agent.fishing_stats import FishingSessionTracker
from maapetit.agent.fishing_stop import (
    FishingStopController,
    FishingStopPolicy,
    format_stop_reason_tag,
    parse_fishing_stop_policy,
)
from maapetit.agent.fishing_vision import (
    CENTER_TOAST_ROI,
    MAX_EAT_ATTEMPTS,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    FishingVision,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    format_harvest_summary,
    has_fishing_blocking_popup_cue,
    is_cast_line_active,
    is_idle_hud,
    make_idle_hud_ready_fn,
    make_pre_eat_ready_fn,
    retract_cast_and_wait,
    run_reel_loop,
    set_left_hold,
)
from maapetit.agent.food_vision import FoodVision, perform_safe_eat
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.img_types import Frame
from maapetit.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from maapetit.agent.navigation.controller import ForegroundInput
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import active_clock, task_time
from maapetit.agent.tree_chopping_line import (
    LineBranch,
    LineLight,
    LineRouteView,
    game_hour_now,
    line_light,
    observe_line_route,
    set_line_light,
)
from maapetit.agent.tree_chopping_vision import GRID_STEP_Y, PLAYER_TILE_CENTER_XY

from . import tree_chopping as tc
from . import tree_chopping_line_route as line_route

# --- Spot detection ------------------------------------------------------------------------------------
# Cast range: a fish shadow this close to the player (screen distance) is worth stopping for. Further up the
# screen the fish is out of reach anyway, and stopping there would only walk the character around it.
SHADOW_REACH_PX: float = 380.0
# Never fish twice from the same place: after a spot the patrol walks at least this far (~1.5 road tiles) so a
# fish that survived a cast does not keep re-triggering the stop on the same tile.
SPOT_MIN_GAP_PX: float = 110.0
DEFAULT_SPOT_INTERVAL_TILES: float = 3.0
MAX_SPOT_INTERVAL_TILES: float = 20.0
MIN_SPOT_CATCHES: int = 1
MAX_SPOT_CATCHES: int = 5
# One `W` step while patrolling; longer ones only when nothing is close ahead.
PATROL_STEP_S: float = 0.30

SPOT_TRIGGERS: tuple[str, ...] = ("shadow", "distance")
END_POLICIES: tuple[str, ...] = ("stop", "bounce")

_LINE_MODE_CONFIG = FishingModeConfig(mode_label="巡线自动钓鱼")

STEP_CAP: int = 1200  # One patrol lap: ~90 road tiles of forward travel plus corner work.
BOUNCE_MAX_LAPS: int = 1


def _runtime_hooks() -> FishingRuntimeHooks:
    return FishingRuntimeHooks.from_namespace(globals())


@dataclass(frozen=True)
class FishingLineConfig:
    """Resolved `custom_action_param` for one patrol-fishing run."""

    spot_trigger: str = "shadow"
    spot_interval_tiles: float = DEFAULT_SPOT_INTERVAL_TILES
    spot_casts: int = 1
    end_policy: str = "stop"
    shadow_reach_px: float = SHADOW_REACH_PX
    cast_hold: float = 0.35
    bite_timeout: float = 18.0
    reel_timeout: float = 45.0
    auto_aim: bool = True
    auto_eat: bool = True
    record_harvest: bool = True
    align_camera: bool = True
    target_quality: str = "all"

    @property
    def spot_interval_px(self) -> float:
        """Distance between distance-triggered spots, in forward travel px (`GRID_STEP_Y` per road tile)."""
        return max(1.0, float(self.spot_interval_tiles)) * float(GRID_STEP_Y)

    @property
    def shadow_spots(self) -> bool:
        return self.spot_trigger == "shadow"

    def trigger_note_zh(self) -> str:
        if self.shadow_spots:
            return f"看到 {self.shadow_reach_px:.0f}px 内鱼影就停"
        return f"每走 {self.spot_interval_tiles:g} 格停一次"


def _as_float(raw: object, default: float) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _as_int(raw: object, default: int) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default


def parse_config(params: Mapping[str, object]) -> FishingLineConfig:
    """Read `custom_action_param` into a `FishingLineConfig` (unknown values fall back to safe defaults)."""
    trigger = str(params.get("spot_trigger", "shadow")).strip().lower()
    if trigger not in SPOT_TRIGGERS:
        trigger = "shadow"
    end_policy = str(params.get("end_policy", "stop")).strip().lower()
    if end_policy not in END_POLICIES:
        end_policy = "stop"
    interval = _as_float(params.get("spot_interval_tiles"), DEFAULT_SPOT_INTERVAL_TILES)
    casts = _as_int(params.get("spot_casts"), 1)
    return FishingLineConfig(
        spot_trigger=trigger,
        spot_interval_tiles=max(1.0, min(MAX_SPOT_INTERVAL_TILES, interval)),
        spot_casts=max(MIN_SPOT_CATCHES, min(MAX_SPOT_CATCHES, casts)),
        end_policy=end_policy,
        shadow_reach_px=max(120.0, min(560.0, _as_float(params.get("shadow_reach_px"), SHADOW_REACH_PX))),
        cast_hold=max(0.08, min(1.5, _as_float(params.get("cast_hold"), 0.35))),
        bite_timeout=max(8.0, min(40.0, _as_float(params.get("bite_timeout"), 18.0))),
        reel_timeout=max(15.0, min(60.0, _as_float(params.get("reel_timeout"), 45.0))),
        auto_aim=bool(params.get("auto_aim", True)),
        auto_eat=bool(params.get("auto_eat", True)),
        record_harvest=bool(params.get("record_harvest", True)),
        align_camera=bool(params.get("align_camera", True)),
        target_quality=normalize_fish_target_quality(params.get("target_quality", "all")),
    )


class SpotSchedule:
    """Distance bookkeeping that decides when the patrol stops to fish.

    Two independent triggers share one counter: `"distance"` fires on travel alone, `"shadow"` needs a fish
    in reach and refuses to fire again within `SPOT_MIN_GAP_PX` of the last spot.
    """

    def __init__(self, cfg: FishingLineConfig) -> None:
        self._cfg = cfg
        self.since_px = 0.0
        self.spots = 0

    def add_travel(self, px: float) -> None:
        self.since_px = max(0.0, self.since_px + float(px))

    def due(self, shadow_in_reach: bool) -> str | None:
        """Return the trigger name when the patrol should stop and fish here, else `None`."""
        if self._cfg.shadow_spots:
            if shadow_in_reach and self.since_px >= SPOT_MIN_GAP_PX:
                return "shadow"
            return None
        if self.since_px >= self._cfg.spot_interval_px:
            return "distance"
        return None

    def remaining_px(self) -> float | None:
        """Forward travel left until the next distance spot (`None` when shadows trigger the spots)."""
        if self._cfg.shadow_spots:
            return None
        return max(0.0, self._cfg.spot_interval_px - self.since_px)

    def reset(self) -> None:
        self.since_px = 0.0
        self.spots += 1


@dataclass(frozen=True)
class FishingLineResult:
    """Outcome of one patrol run, for the action's logs and tests."""

    ok: bool
    outcome: str
    casts: int = 0
    catches: int = 0
    spots: int = 0
    food_eaten: int = 0
    grid_steps: int = 0


@dataclass
class SpotOutcome:
    """What one stop-to-fish episode did."""

    stopped: bool = False
    network_error: str = ""
    stop_reason: str = ""
    catches: int = 0
    casts: int = 0
    food_eaten: int = 0
    no_fish: bool = False


def _shadow_in_reach(frame, tracker: CoastalAdaptiveTracker, cfg: FishingLineConfig) -> bool:
    """Whether a fish shadow the pole could reach shows in `frame`."""
    if frame is None:
        return False
    shadows: list[FishShadow] = detect_fish_shadows(frame, tracker=tracker)
    if not shadows:
        return False
    reachable = [s for s in shadows if float(s.dist_to_player) <= float(cfg.shadow_reach_px)]
    return bool(select_fish_shadows(reachable, cfg.target_quality))


def _trim_for_rail(view: LineRouteView) -> tuple[str | None, float]:
    """Lateral `A`/`D` held while walking to bring the feet back onto the line."""
    ox = float(PLAYER_TILE_CENTER_XY[0])
    if view.rail_x is None:
        return (None, 0.0)
    rail_dx = float(view.rail_x) - ox
    if abs(rail_dx) <= tc.TRIM_DEADBAND_PX:
        return (None, 0.0)
    return (
        ("right" if rail_dx > 0.0 else "left"),
        min(tc.LATERAL_TRIM_MAX_S, tc.LATERAL_TRIM_GAIN * abs(rail_dx) / tc.LATERAL_STEER_PX_PER_S),
    )


def _step_duration(
    targets: list[float],
    *,
    ahead_px: float,
    dead_s: float,
    fwd_speed: float,
    walk_step_s: float,
) -> float:
    """How long to hold `W` this step: stop just short of the nearest thing worth stopping for."""
    if targets:
        tgt = max(targets)
        travel = -tgt - (line_route.STEP_AIM_FAR_PX if tgt < -90.0 else line_route.STEP_AIM_PX)
        return max(0.08, min(tc.CRUISE_STEP_S, dead_s + max(0.0, travel) / max(1.0, fwd_speed)))
    if ahead_px >= 300.0:
        return max(float(walk_step_s), tc.CRUISE_STEP_S)
    return float(walk_step_s)


def _ensure_stamina(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: FishingVision,
    food_vision: FoodVision,
    frame: Frame | None,
    *,
    auto_eat: bool,
    dialogue_detector: DialogueDetector | None = None,
) -> tuple[bool, int, Frame | None]:
    """Eat a portable food when the hunger HUD reads 0; `(ok, eaten, latest_frame)`.

    Mirrors `tree_chopping._ensure_stamina` but with the fishing HUD as the idle gate: the rod's `Tab` badge
    must be visible, i.e. no line in the water and no menu open, before `Z` is safe to press.
    """
    if frame is None:
        return (True, 0, frame)
    food_st = food_vision.inspect(frame) if food_vision.ready else None
    if food_st is None or not (food_st.hud_visible and food_st.hunger_zero):
        return (True, 0, frame)
    adapter.release()
    if not auto_eat:
        runtime.log("检测到饥饿值为 0 且未开启自动吃食物，巡线自动钓鱼安全停止。")
        return (False, 0, frame)
    if food_st.hud_visible and not food_st.food_configured:
        runtime.log("检测到饥饿值为 0，但快捷栏未配置食物，巡线自动钓鱼安全停止。")
        return (False, 0, frame)
    ok, eaten_now, latest = perform_safe_eat(
        runtime,
        food_vision,
        frame,
        max_attempts=MAX_EAT_ATTEMPTS,
        idle_hud_ready_fn=make_idle_hud_ready_fn(vision),
        pre_eat_ready_fn=make_pre_eat_ready_fn(vision, dialogue_detector=dialogue_detector),
        pre_eat_settle_s=0.12,
    )
    if ok:
        return (True, eaten_now, latest)
    runtime.log("连续 2 次按 Z 后饥饿值仍为 0（餐食已耗尽或处于冷却），巡线自动钓鱼安全停止。")
    return (False, 0, latest)


def fish_one_spot(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: FishingVision,
    coastal: CoastalVision,
    tracker: CoastalAdaptiveTracker,
    detector: DialogueDetector,
    food_vision: FoodVision,
    cfg: FishingLineConfig,
    stop_ctrl: FishingStopController,
    network_guard: NetworkReconnectGuard,
    stats: FishingSessionTracker,
    harvest: Counter[str],
    *,
    cast_no: int,
    catch_no: int,
) -> SpotOutcome:
    """Run `cfg.spot_casts` stationary casts from where the character stands, then leave the rod idle.

    `cast_no` / `catch_no` only feed the log lines (they keep counting across spots).
    """
    outcome = SpotOutcome()
    aim_enabled = cfg.auto_aim and coastal.reticle_ready
    exhausted_recoveries = 0
    cast_is_gold = False

    def _detect_spot_fish(frame):
        return detect_fish_shadows(frame, tracker=tracker)

    for cast_idx in range(cfg.spot_casts):
        if runtime.stopped:
            outcome.stopped = True
            outcome.stop_reason = "手动停止"
            return outcome
        if cast_idx > 0 and not _shadow_in_reach(runtime.capture(), tracker, cfg):
            outcome.no_fish = True
            runtime.log("这个点位已经看不到鱼影，收起鱼竿继续巡线。", detail=True)
            break

        pre_frame = runtime.capture()
        if pre_frame is None:
            break
        pre_net = check_network_guard(
            network_guard, runtime, pre_frame, vision, adapter, hooks=_runtime_hooks()
        )
        match pre_net:
            case NetworkFatal(message=msg):
                outcome.network_error = msg
                outcome.stop_reason = msg
                return outcome
            case NetworkStopped():
                outcome.stopped = True
                outcome.stop_reason = "手动停止"
                return outcome
            case NetworkRecovered():
                if vision.tool_tab_ready and not ensure_fishing_rod_equipped(runtime, adapter, vision):
                    outcome.stop_reason = "鱼竿切换失败"
                    return outcome
                continue
            case NetworkOk():
                pass

        if runtime.find_text(
            MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=CENTER_TOAST_ROI, frame=pre_frame, ignore_case=True
        ) is not None:
            outcome.stop_reason = "联机生机值已耗尽"
            runtime.log("检测到「联机生机值已耗尽」，巡线自动钓鱼安全停止。")
            return outcome

        d_hit = detector.detect(pre_frame)
        if d_hit is not None:
            runtime.press_key("skip", post_delay=0.5)
            pre_frame = runtime.capture()
            if pre_frame is None:
                break

        if has_fishing_blocking_popup_cue(pre_frame) or (
            (vision.tool_tab_ready or vision.rod_action_ready)
            and not is_idle_hud(vision, pre_frame)
            and not is_cast_line_active(vision, pre_frame)
        ):
            cleared, refreshed = dismiss_fishing_blocking_popup(runtime, pre_frame)
            if cleared:
                pre_frame = refreshed

        if not outcome.casts and vision.tool_tab_ready and vision.is_tool_visible(pre_frame):
            if not ensure_fishing_rod_equipped(runtime, adapter, vision, frame=pre_frame):
                outcome.stop_reason = "鱼竿切换失败"
                return outcome
            pre_frame = runtime.capture()
            if pre_frame is None:
                break

        ok_stam, eaten_now, refreshed = _ensure_stamina(
            runtime, adapter, vision, food_vision, pre_frame, auto_eat=cfg.auto_eat, dialogue_detector=detector
        )
        outcome.food_eaten += eaten_now
        if not ok_stam:
            outcome.stop_reason = "体力不足"
            return outcome
        if refreshed is not None:
            pre_frame = refreshed
        if pre_frame is None:
            break

        reached = stop_ctrl.check(catch_no + outcome.catches)
        if reached is not None:
            outcome.stop_reason = reached
            return outcome

        # ── Cast ────────────────────────────────────────────────────────────────
        already_cast = (
            (vision.tool_tab_ready or vision.rod_action_ready)
            and is_cast_line_active(vision, pre_frame)
            and not vision.is_tool_visible(pre_frame, runtime, allow_ocr=True)
        )
        if already_cast:
            runtime.log(f"第 {cast_no + outcome.casts + 1} 竿检测到已处于抛竿状态，直接等待咬钩。", detail=True)
            outcome.casts += 1
        else:
            cast_is_gold = False
            if aim_enabled:
                aim_res = aim_and_cast_reticle(
                    runtime,
                    adapter,
                    coastal,
                    vision,
                    mode="stationary",
                    fallback_hold_s=cfg.cast_hold,
                    target_quality=cfg.target_quality,
                    fish_detector=_detect_spot_fish,
                    tracker=tracker,
                    abort_check=stop_ctrl.make_duration_abort_check(),
                )
                if aim_res.status == "stopped" or runtime.stopped:
                    outcome.stopped = True
                    outcome.stop_reason = "手动停止"
                    return outcome
                if aim_res.status == "cancelled" and aim_res.cancel_reason == "duration_reached":
                    outcome.stop_reason = stop_ctrl.duration_reason_label()
                    return outcome
                if aim_res.status == "hit_cast":
                    cast_is_gold = bool(aim_res.target_is_gold)
                elif aim_res.status == "fallback_cast":
                    cast_is_gold = bool(aim_res.target_is_gold)
                if aim_res.status == "stamina":
                    eat_res = try_fallback_eat(
                        runtime,
                        food_vision,
                        aim_res.frame if aim_res.frame is not None else pre_frame,
                        auto_eat=cfg.auto_eat,
                        exhausted_recoveries=exhausted_recoveries,
                        reason="检测到角色没有力气无法继续抛竿",
                        mode=_LINE_MODE_CONFIG,
                        fishing_vision=vision,
                        adapter=adapter,
                        dialogue_detector=detector,
                        hooks=_runtime_hooks(),
                    )
                    exhausted_recoveries = eat_res.next_recoveries
                    if isinstance(eat_res, FallbackEatStopped):
                        outcome.stopped = True
                        outcome.stop_reason = "手动停止"
                        return outcome
                    if isinstance(eat_res, FallbackEatBlocked):
                        outcome.stop_reason = "体力不足"
                        return outcome
                    if isinstance(eat_res, FallbackEatRecovered):
                        outcome.food_eaten += 1
                    continue
            else:
                adapter.check()
                set_left_hold(adapter, True, allow_background=not adapter.capture_requires_foreground)
                try:
                    adapter.wait(cfg.cast_hold, restore=False)
                finally:
                    set_left_hold(adapter, False)

            confirm = confirm_cast_entered(runtime, vision, initial_frame=pre_frame)
            if isinstance(confirm, CastConfirmStopped):
                outcome.stopped = True
                outcome.stop_reason = "手动停止"
                return outcome
            if isinstance(confirm, CastConfirmStamina):
                outcome.stop_reason = "体力不足"
                return outcome
            if isinstance(confirm, CastUnconfirmed):
                outcome.casts += 1
                runtime.log(f"第 {cast_no + outcome.casts} 竿未确认进入钓鱼状态，重试抛竿。", detail=True)
                runtime.sleep(0.6)
                continue
            outcome.casts += 1

        # ── Wait for the golden hook ────────────────────────────────────────────
        bite_res = wait_for_bite(
            runtime,
            adapter,
            vision,
            detector,
            food_vision,
            initial_frame=pre_frame,
            bite_timeout=cfg.bite_timeout,
            duration_expired_fn=stop_ctrl.is_duration_reached,
            network_guard=network_guard,
            hooks=_runtime_hooks(),
        )
        if runtime.stopped or isinstance(bite_res, BiteStopped):
            outcome.stopped = True
            outcome.stop_reason = "手动停止"
            return outcome
        if isinstance(bite_res, BiteNetworkFailed):
            outcome.network_error = bite_res.message
            outcome.stop_reason = bite_res.message
            return outcome
        if isinstance(bite_res, BiteNetworkRecovered):
            if vision.tool_tab_ready and not ensure_fishing_rod_equipped(runtime, adapter, vision):
                outcome.stop_reason = "鱼竿切换失败"
                return outcome
            continue
        if isinstance(bite_res, BiteDurationReached):
            outcome.stop_reason = stop_ctrl.duration_reason_label()
            if not bite_res.cast_cancelled:
                retract_cast_and_wait(runtime, adapter, vision)
            return outcome
        if isinstance(bite_res, BiteStamina):
            outcome.casts = max(0, outcome.casts - 1)
            eat_res = try_fallback_eat(
                runtime,
                food_vision,
                bite_res.frame,
                auto_eat=cfg.auto_eat,
                exhausted_recoveries=exhausted_recoveries,
                reason="检测到角色没有力气无法抛竿",
                mode=_LINE_MODE_CONFIG,
                fishing_vision=vision,
                adapter=adapter,
                dialogue_detector=detector,
                hooks=_runtime_hooks(),
            )
            exhausted_recoveries = eat_res.next_recoveries
            if isinstance(eat_res, FallbackEatStopped):
                outcome.stopped = True
                outcome.stop_reason = "手动停止"
                return outcome
            if isinstance(eat_res, FallbackEatBlocked):
                outcome.stop_reason = "体力不足"
                return outcome
            if isinstance(eat_res, FallbackEatRecovered):
                outcome.food_eaten += 1
            continue
        if isinstance(bite_res, BiteCancelled):
            runtime.sleep(0.5)
            continue
        if isinstance(bite_res, (BiteTimeout, BiteEscaped)):
            exhausted_recoveries = 0
            runtime.log(
                f"第 {cast_no + outcome.casts} 竿等待 {cfg.bite_timeout:.0f}s 未检测到咬钩图标，收竿重抛。",
                detail=True,
            )
            retract_cast_and_wait(runtime, adapter, vision)
            continue
        exhausted_recoveries = 0

        # ── Reel ────────────────────────────────────────────────────────────────
        dialogue_catch_frame = None
        toast_frames: tuple[Frame, ...] = ()
        if isinstance(bite_res, BiteEarlyDialogue):
            reel_outcome = "new_catch"
            dialogue_catch_frame = bite_res.frame
        else:
            dismiss_overlay = make_overlay_dismisser(runtime, hooks=_runtime_hooks())
            reel_result = run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                detect_reticle=(
                    (lambda img: detect_runtime_reticle(coastal, runtime, img))
                    if coastal.reticle_ready
                    else None
                ),
                reel_timeout=cfg.reel_timeout,
                allow_background=not adapter.capture_requires_foreground,
                dismiss_blocking_popup=dismiss_overlay,
                check_network_disconnect=make_reel_network_checker(
                    runtime,
                    adapter,
                    vision,
                    network_guard,
                    dismiss_overlay_fn=dismiss_overlay,
                    hooks=_runtime_hooks(),
                ),
            )
            reel_outcome = reel_result.outcome
            if reel_result.dialogue_frame is not None:
                dialogue_catch_frame = reel_result.dialogue_frame
            toast_frames = reel_result.catch_toast_frames

        if runtime.stopped or reel_outcome == "stopped":
            outcome.stopped = True
            outcome.stop_reason = "手动停止"
            return outcome
        if reel_outcome == "network_failed":
            outcome.network_error = "网络断开"
            outcome.stop_reason = "网络断开"
            return outcome

        if reel_outcome in ("new_catch", "caught"):
            settled = settle_catch_outcome(
                runtime,
                vision,
                detector,
                reel_outcome=reel_outcome,
                cast_idx=cast_no + outcome.casts,
                red_pauses=reel_result.red_events if not isinstance(bite_res, BiteEarlyDialogue) else 0,
                record_harvest=cfg.record_harvest,
                dialogue_frame=dialogue_catch_frame,
                toast_frames=toast_frames,
                new_catch_log_suffix="，自动关闭气泡",
                hooks=_runtime_hooks(),
            )
            if isinstance(settled, CastCaught):
                outcome.catches += 1
                stop_ctrl.note_catch()
                if cfg.record_harvest and settled.name:
                    harvest[settled.name] += 1
                stats.try_detect_account(
                    runtime,
                    frame=toast_frames[0] if toast_frames else (dialogue_catch_frame if settled.is_new else None),
                )
                stats.record_catch(
                    settled.name,
                    is_gold=cast_is_gold,
                    rarity=settled.rarity,
                    is_radiant=settled.is_radiant,
                    is_new=settled.is_new,
                    red_pauses=0 if isinstance(bite_res, BiteEarlyDialogue) else reel_result.red_events,
                    casts=cast_no + outcome.casts,
                    eats=outcome.food_eaten,
                    timeouts=0,
                )
                if settled.stopped or runtime.stopped:
                    outcome.stopped = True
                    outcome.stop_reason = "手动停止"
                    return outcome
            elif settled.stopped or runtime.stopped:
                outcome.stopped = True
                outcome.stop_reason = "手动停止"
                return outcome
        elif reel_outcome == "focus_lost":
            runtime.log("收线期间游戏窗口不可捕获或已最小化，已安全松开左键。", detail=True)
        else:
            runtime.log(f"收线超过 {cfg.reel_timeout:.0f}s，已安全松开左键。", detail=True)

        reached = stop_ctrl.check(catch_no + outcome.catches)
        if reached is not None:
            outcome.stop_reason = reached
            return outcome
        runtime.sleep(0.55 if (reel_outcome == "caught" and cfg.record_harvest) else 0.65)

    return outcome


def run_fishing_line(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: FishingVision,
    cfg: FishingLineConfig,
    stop_policy: FishingStopPolicy,
    *,
    network_guard: NetworkReconnectGuard | None = None,
    dialogue_detector: DialogueDetector | None = None,
    food_vision: FoodVision | None = None,
) -> FishingLineResult:
    """Follow the white line around the pond, stopping to fish at every spot; see the module docstring."""
    f_vision = FoodVision() if food_vision is None else food_vision
    d_detector = (
        DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        if dialogue_detector is None
        else dialogue_detector
    )
    coastal = CoastalVision()
    tracker = CoastalAdaptiveTracker()
    net_guard = NetworkReconnectGuard() if network_guard is None else network_guard
    observe = observe_line_route
    ox = float(PLAYER_TILE_CENTER_XY[0])

    stop_ctrl = FishingStopController(stop_policy)
    stop_ctrl.start()
    stats = FishingSessionTracker(
        "coastal",
        record_harvest=cfg.record_harvest,
        meta={
            "line_route": True,
            "spot_trigger": cfg.spot_trigger,
            "spot_casts": cfg.spot_casts,
            "end_policy": cfg.end_policy,
            "target_quality": cfg.target_quality,
        },
        clock=active_clock(),
    )
    stats.try_detect_account(runtime)
    schedule = SpotSchedule(cfg)
    harvest: Counter[str] = Counter()

    casts = catches = food_eaten = grid_steps = 0
    laps = 0
    stop_reason = ""
    network_error_reason = ""

    def _summary(ending: str) -> str:
        reason_tag = "" if ending == "已停止" else format_stop_reason_tag(stop_reason)
        eat_note = f"，自动进食 {food_eaten} 次" if food_eaten > 0 else ""
        harvest_summary = format_harvest_summary(harvest, catches, fish_rarity=stats.fish_rarity)
        harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
        return (
            f"巡线自动钓鱼{ending}{reason_tag}：巡到 {schedule.spots} 个钓位，抛竿 {casts} 次，"
            f"完成收竿 {catches} 次{eat_note}{harvest_note}。"
        )

    light = line_light(game_hour_now())
    set_line_light(light)  # Brightness limits follow the server clock (refreshed every step).

    try:
        if not vision.bite_ready:
            runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动巡线自动钓鱼。")
            return FishingLineResult(False, "missing_bite_template")
        if not ensure_fishing_rod_equipped(runtime, adapter, vision):
            return FishingLineResult(False, "rod_equip_failed")
        tc._ensure_walk_mode(runtime, adapter, runtime.capture())
        if cfg.align_camera:
            tc._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)
        frame = runtime.capture()
        if frame is None:
            runtime.log("未获取到游戏画面，巡线自动钓鱼停止。")
            return FishingLineResult(False, "empty_frame")

        if cfg.align_camera:
            line_route._align_camera_to_line(runtime, adapter)
            frame = line_route._capture_or(runtime, frame)
        view = observe(frame)
        k_start = line_route._start_quarter_turns(view)
        if k_start is None:
            runtime.log(
                "未在角色脚下找到白线。巡线钓鱼需要：路面铺耕种土路，路中间印上「印花 → 绿茵场」白线；"
                "请站在路线起点的白线上，并先把镜头转到白线朝屏幕上方延伸、前方一段不被挡住，再启动。"
            )
            return FishingLineResult(False, "no_start_line")
        if k_start != 0:
            if not cfg.align_camera:
                runtime.log("白线没有朝屏幕上方延伸，且未开启自动转镜头：请把镜头转到路线朝前的方向再启动。")
                return FishingLineResult(False, "no_start_line")
            line_route._turn_quarter(runtime, adapter, k_start)
            frame = line_route._capture_or(runtime, frame)
            view = observe(frame)
            runtime.log(f"已将镜头转{line_route._quarter_turn_zh(k_start)}，让白线朝屏幕上方延伸。", detail=True)
        lighting_zh = "夜间" if view.lighting == "night" else "白天"
        runtime.log(
            f"巡线自动钓鱼已启动（白线路线：{lighting_zh}，{line_route._light_zh(light)}；{cfg.trigger_note_zh()}，"
            f"每个钓位最多 {cfg.spot_casts} 竿，"
            f"{'走到尽头后原路返回' if cfg.end_policy == 'bounce' else '走到尽头结束'}）。"
        )

        prev_rail_x: float | None = None
        pending_progress_px = 0.0
        fwd_speed = tc.WALK_SPEED_INIT_PX_S
        speed_probe: tuple[float, LineRouteView] | None = None
        walk_chain = 0
        off_line_recoveries = 0
        lost_count = 0
        corner_aligns = 0
        corner = None
        came_from: str | None = None
        since_turn_px = 0.0
        hidden_walks = 0
        end_dy: float | None = None
        end_confirmed = False
        blind_probes = 0
        back_steps = 0
        no_shadow_hint = False

        def _walk(binding: str, seconds: float) -> None:
            tc._hold_binding_timed(adapter, binding, seconds)
            runtime.sleep(0.05)

        def _new_leg() -> None:
            nonlocal end_dy, end_confirmed, blind_probes, back_steps, hidden_walks, corner_aligns, corner
            nonlocal prev_rail_x, came_from
            end_dy, end_confirmed, blind_probes, back_steps = None, False, 0, 0
            hidden_walks, corner_aligns, corner = 0, 0, None
            prev_rail_x = None
            came_from = None

        def _back_onto_end(seen: LineRouteView | None) -> None:
            """Walked past the line's end: `S` back onto its last tile."""
            nonlocal pending_progress_px, end_confirmed, end_dy
            past = seen
            for _ in range(3):
                if past is None or past.gap_behind_px is None:
                    break
                gap = float(past.gap_behind_px)
                if gap <= line_route.END_ON_TILE_GAP_PX:
                    break
                back_steps_local = max(0.14, min(0.60, tc.BACKWARD_TURN_S + gap / fwd_speed))
                _walk("backward", back_steps_local)
                pending_progress_px -= gap
                past = line_route._settled_line_view(runtime, observe)
            end_confirmed = True
            end_dy = None

        def _fish_here(trigger: str) -> FishingLineResult | None:
            """Hand the rod to one spot episode, then re-align the camera onto the line."""
            nonlocal casts, catches, food_eaten, grid_steps, stop_reason, network_error_reason
            nonlocal corner, came_from, end_dy, end_confirmed, blind_probes, back_steps, hidden_walks
            nonlocal prev_rail_x, speed_probe, walk_chain, corner_aligns

            spot = fish_one_spot(
                runtime,
                adapter,
                vision,
                coastal,
                tracker,
                d_detector,
                f_vision,
                cfg,
                stop_ctrl,
                net_guard,
                stats,
                harvest,
                cast_no=casts,
                catch_no=catches,
            )
            casts += spot.casts
            catches += spot.catches
            food_eaten += spot.food_eaten
            schedule.reset()
            if spot.catches > 0:
                runtime.log(
                    f"钓位完成（第 {schedule.spots} 个）：本次 {spot.catches} 条，累计 {catches} 条。"
                )
            elif spot.casts > 0:
                runtime.log(f"这个钓位没有鱼获（抛竿 {spot.casts} 次），继续沿线巡。", detail=True)
            if spot.network_error:
                network_error_reason = spot.network_error
                stop_reason = spot.network_error
                return FishingLineResult(False, "network_disconnected", casts, catches, schedule.spots, food_eaten, grid_steps)
            if spot.stop_reason and not spot.stopped:
                stop_reason = spot.stop_reason
                return FishingLineResult(True, "stopped_condition", casts, catches, schedule.spots, food_eaten, grid_steps)
            if spot.stopped:
                stop_reason = "手动停止"
                return FishingLineResult(False, "stopped", casts, catches, schedule.spots, food_eaten, grid_steps)
            # Aiming turned the camera; walk again only once the line runs up the screen again.
            if cfg.align_camera:
                tc._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                line_route._align_camera_to_line(runtime, adapter, max_iters=4)
            _new_leg()
            speed_probe, walk_chain = None, 0
            return None

        while grid_steps < STEP_CAP and not runtime.stopped:
            t_loop = time.perf_counter()
            light = line_light(game_hour_now())
            set_line_light(light)
            probe, speed_probe = speed_probe, None
            chain_before, walk_chain = walk_chain, 0
            frame = runtime.capture()
            if frame is None:
                return FishingLineResult(False, "empty_frame", casts, catches, schedule.spots, food_eaten, grid_steps)

            rec = net_guard.check_and_recover(runtime, frame, adapter=adapter, require_visual_hint=True)
            match rec:
                case NetworkOk():
                    pass
                case NetworkRecovered():
                    if cfg.align_camera:
                        tc._pitch_to_top_down(runtime, adapter, steps=4, dy_step=180)
                        line_route._align_camera_to_line(runtime, adapter, max_iters=4)
                    prev_rail_x = None
                    continue
                case NetworkFatal() | NetworkStopped():
                    return FishingLineResult(
                        False, "network_disconnected", casts, catches, schedule.spots, food_eaten, grid_steps
                    )

            if tc._has_vitality_exhausted_toast(runtime, frame):
                runtime.log("检测到「联机生机值已耗尽」，巡线自动钓鱼安全停止。")
                return FishingLineResult(
                    True, "vitality_exhausted", casts, catches, schedule.spots, food_eaten, grid_steps
                )

            ok_stam, eaten_now, frame = _ensure_stamina(
                runtime, adapter, vision, f_vision, frame, auto_eat=cfg.auto_eat, dialogue_detector=d_detector
            )
            food_eaten += eaten_now
            if not ok_stam:
                return FishingLineResult(
                    True, "no_stamina", casts, catches, schedule.spots, food_eaten, grid_steps
                )
            if frame is None:
                continue

            view = observe(frame)
            if (
                cfg.align_camera
                and view.skew_deg is not None
                and view.leg_rows >= line_route.LINE_SKEW_MIN_ROWS
                and abs(view.skew_deg) > line_route.LINE_YAW_RETRIM_DEG
            ):
                runtime.log(f"镜头偏转 {view.skew_deg:+.1f}°，按白线回正镜头。", detail=True)
                line_route._align_camera_to_line(runtime, adapter, max_iters=3)
                prev_rail_x = None
                probe = None
                refreshed = runtime.capture()
                if refreshed is not None:
                    frame = refreshed
                    view = observe(frame)

            if probe is not None:
                p_dur, p_view = probe
                p_shift = (
                    view.rail_x - p_view.rail_x if view.rail_x is not None and p_view.rail_x is not None else 0.0
                )
                moved = line_route._landmark_progress(p_view, view, pending_progress_px, p_shift)
                if moved is not None:
                    sample = max(0.0, moved - line_route.WALK_GLIDE_PX) / max(0.05, p_dur - tc.WALK_DEAD_S)
                    sample = max(tc.WALK_SPEED_MIN_PX_S, min(tc.WALK_SPEED_MAX_PX_S, sample))
                    fwd_speed = (1.0 - tc.WALK_SPEED_EMA) * fwd_speed + tc.WALK_SPEED_EMA * sample
                    pending_progress_px = moved
            prev_rail_x = float(view.rail_x) if view.rail_x is not None else None
            if end_dy is not None:
                end_dy = float(end_dy + pending_progress_px)
            if corner is not None:
                corner = LineBranch(corner.side, corner.dy + pending_progress_px, corner.reach_px, corner.jog)
            since_turn_px += max(0.0, pending_progress_px)
            if since_turn_px >= GRID_STEP_Y:
                came_from = None
            schedule.add_travel(max(0.0, pending_progress_px))
            pending_progress_px = 0.0
            corner = line_route._track_corner(corner, view, came_from)
            if view.end_ahead and view.ahead_px >= line_route.LEG_GOES_ON_PX:
                end_dy = -float(view.ahead_px)
            elif view.ahead_px >= line_route.LEG_GOES_ON_PX and not view.end_ahead:
                end_dy = None
            if view.ahead_px >= line_route.LEG_GOES_ON_PX:
                blind_probes, back_steps, end_confirmed = 0, 0, False

            grid_steps += 1
            runtime.log(
                f"#{grid_steps:03d} {line_route._view_log(view)} "
                f"钓位={schedule.spots} 距下一钓位={'鱼影触发' if cfg.shadow_spots else f'{schedule.remaining_px() or 0.0:.0f}px'} "
                f"速度={fwd_speed:.0f} 感知={(time.perf_counter() - t_loop) * 1000.0:.0f}ms",
                detail=True,
            )

            reached = stop_ctrl.check(catches)
            if reached is not None:
                runtime.log(f"已满足停止条件（{reached}），巡线自动钓鱼收尾。")
                stop_reason = reached
                return FishingLineResult(
                    True, "stopped_condition", casts, catches, schedule.spots, food_eaten, grid_steps
                )

            br_here = line_route._branch_at_feet(view, came_from)
            if br_here is None and corner is not None and (
                -line_route.CORNER_AT_FEET_DY_PX <= corner.dy <= line_route.CORNER_PASSED_DY_PX
            ):
                br_here = corner  # Seen on the way here; hidden now by the character or a bush.
            corner_here = br_here is not None and view.ahead_px < line_route.LEG_GOES_ON_PX

            # 0. No leg through the feet: a gap the sprite/crown hides, or the line is really lost.
            if (
                view.rail_x is None
                and not corner_here
                and (view.resume_ahead_px is not None or hidden_walks > 0 or came_from is not None)
                and hidden_walks < line_route.HIDDEN_WALK_MAX
            ):
                hidden_walks += 1
                runtime.log("白线被挡住，按原方向继续走一步。", detail=True)
                hidden_s = PATROL_STEP_S
                if corner is not None and corner.dy < -line_route.CORNER_AT_FEET_DY_PX:
                    travel = -corner.dy - line_route.STEP_AIM_PX - line_route.WALK_GLIDE_PX
                    hidden_s = max(0.08, min(hidden_s, tc.WALK_DEAD_S + max(0.0, travel) / fwd_speed))
                _walk("forward", hidden_s)
                moved = fwd_speed * max(0.0, hidden_s - tc.WALK_DEAD_S) + line_route.WALK_GLIDE_PX
                pending_progress_px += moved
                continue
            if view.rail_x is None and not corner_here:
                lost_count += 1
                if lost_count > line_route.LINE_LOST_MAX:
                    runtime.log(
                        "看不到脚下的白线，巡线自动钓鱼停止。请检查白线是否连续、有没有被物件挡住。"
                    )
                    return FishingLineResult(
                        False, "line_lost", casts, catches, schedule.spots, food_eaten, grid_steps
                    )
                runtime.log("脚下看不到白线，先退回一小步再找。", detail=True)
                _walk("backward", tc.BACKWARD_TURN_S + 0.12)
                pending_progress_px -= fwd_speed * 0.12
                continue
            lost_count = 0

            # 1. Off the line: back onto it before deciding anything else.
            if view.rail_x is not None and abs(view.rail_x - ox) > tc.RAIL_OFF_ROAD_PX and not corner_here:
                if off_line_recoveries < tc.OFF_ROAD_MAX_RECOVERIES:
                    off_line_recoveries += 1
                    runtime.log(f"角色偏离白线 {view.rail_x - ox:+.0f}px，先横移回到线上。", detail=True)
                    final_rail, _side = tc._recenter_on_rail(
                        runtime,
                        adapter,
                        None,
                        None,
                        min_offset_px=tc.RAIL_OFF_ROAD_PX,
                        log_tag="偏离白线后",
                        observe=observe,
                    )
                    prev_rail_x = final_rail
                    continue
            else:
                off_line_recoveries = 0

            dead_s = tc.WALK_DEAD_S if chain_before >= 1 else tc.WALK_DEAD_FROM_REST_S

            # 2. The line turns off this tile: line the row up with the branch, then turn the camera onto it.
            if corner_here and br_here is not None:
                if corner_aligns < line_route.CORNER_ALIGN_MAX and br_here.dy < -line_route.CORNER_ROW_AHEAD_TOL_PX:
                    corner_aligns += 1
                    travel = -br_here.dy - line_route.END_BACK_AIM_PX - line_route.WALK_GLIDE_PX
                    dur = max(0.08, min(0.30, dead_s + max(0.0, travel) / fwd_speed))
                    _walk("forward", dur)
                    moved = fwd_speed * max(0.0, dur - dead_s) + line_route.WALK_GLIDE_PX
                    pending_progress_px += moved
                    continue
                if corner_aligns < line_route.CORNER_ALIGN_MAX and br_here.dy > line_route.CORNER_ROW_BEHIND_TOL_PX:
                    corner_aligns += 1
                    dur = max(
                        0.14,
                        min(0.45, tc.BACKWARD_TURN_S + (br_here.dy - line_route.END_BACK_AIM_PX) / fwd_speed),
                    )
                    _walk("backward", dur)
                    pending_progress_px -= fwd_speed * max(0.0, dur - tc.BACKWARD_TURN_S)
                    continue
                if br_here.jog:
                    # Z bend: the next leg runs the same way one tile aside — one standing step across it.
                    east = br_here.side == "east"
                    runtime.log(
                        f"白线在脚下向{'右' if east else '左'}错开一格后继续向前（Z 字弯），横移一格接上，不转镜头。",
                        detail=True,
                    )
                    sign = 1.0 if east else -1.0
                    next_leg_dx = (float(view.rail_x) - ox if view.rail_x is not None else 0.0) + sign * 100.0
                    tap_s = max(
                        0.05,
                        min(0.40, (abs(next_leg_dx) - tc.STAND_LATERAL_GLIDE_PX) / tc.STAND_LATERAL_PX_PER_S),
                    )
                    tc._hold_binding_timed(adapter, "right" if east else "left", tap_s)
                    runtime.sleep(0.10)
                    _new_leg()
                    came_from, since_turn_px = ("west" if east else "east"), 0.0
                    continue
                k = -1 if br_here.side == "west" else 1
                if not cfg.align_camera:
                    runtime.log("白线在此转弯，但未开启自动转镜头，巡线自动钓鱼停止。")
                    return FishingLineResult(
                        False, "corner_needs_camera", casts, catches, schedule.spots, food_eaten, grid_steps
                    )
                runtime.log(
                    f"白线在脚下向{'左' if k < 0 else '右'}拐，镜头转 90° 让下一段朝前。",
                    detail=True,
                )
                line_route._turn_quarter(runtime, adapter, k)
                _new_leg()
                came_from, since_turn_px = ("east" if k > 0 else "west"), 0.0
                continue

            # 3. A fishing spot here? Stop and fish before walking past it.
            shadow_here = False
            if cfg.shadow_spots and schedule.remaining_px() is None:
                shadow_here = _shadow_in_reach(frame, tracker, cfg)
                if shadow_here:
                    no_shadow_hint = False
                elif not no_shadow_hint and schedule.since_px > 8.0 * GRID_STEP_Y:
                    no_shadow_hint = True
                    runtime.log(
                        "沿白线走了 8 格还没看到抛得到的鱼影：可能是池塘离路太远或水面太小认不出鱼影，"
                        "可以把池塘挪近一格，或改用「每走固定距离停一次」照样抛竿。"
                    )
            trigger = schedule.due(shadow_here)
            if trigger is not None:
                runtime.log(
                    f"停下钓鱼（{'看到鱼影' if trigger == 'shadow' else f'已走 {schedule.since_px:.0f}px'}）。"
                )
                finished = _fish_here(trigger)
                if finished is not None:
                    return finished
                continue

            # 4. The line goes on ahead: walk, steering onto it, just far enough for the next stop.
            corner_left = corner is not None and corner.dy < -line_route.CORNER_AT_FEET_DY_PX
            hidden_on = view.resume_ahead_px is not None and view.ahead_px < line_route.LEG_GOES_ON_PX
            hidden_walks = hidden_walks + 1 if hidden_on else 0
            end_left = end_dy is not None and end_dy < -(line_route.STEP_AIM_PX + 15.0) and view.under_feet
            if (
                view.ahead_px >= line_route.LEG_GOES_ON_PX
                or end_left
                or corner_left
                or (hidden_on and hidden_walks <= line_route.HIDDEN_WALK_MAX)
            ):
                targets: list[float] = [
                    b.dy
                    for b in view.branches
                    if -view.ahead_px - 0.5 * GRID_STEP_Y <= b.dy < -line_route.CORNER_AT_FEET_DY_PX
                ]
                if end_dy is not None:
                    targets.append(end_dy)
                if corner is not None and corner.dy < -line_route.CORNER_AT_FEET_DY_PX:
                    targets.append(corner.dy)
                remaining = schedule.remaining_px()
                if remaining is not None:
                    targets.append(-float(remaining))
                step_dur = _step_duration(
                    targets,
                    ahead_px=view.ahead_px,
                    dead_s=dead_s,
                    fwd_speed=fwd_speed,
                    walk_step_s=PATROL_STEP_S,
                )
                trim_key, trim_s = _trim_for_rail(view)
                walk_chain = chain_before + 1
                if chain_before >= 1 and step_dur >= tc.SPEED_SAMPLE_MIN_STEP_S:
                    speed_probe = (float(step_dur), view)
                tc._walk_forward_with_trim(adapter, step_dur, trim_key, trim_s)
                runtime.sleep(0.05)
                moved = fwd_speed * max(0.0, step_dur - dead_s) + line_route.WALK_GLIDE_PX
                pending_progress_px += moved
                if cfg.align_camera and grid_steps % 10 == 0:
                    tc._pitch_to_top_down(runtime, adapter, steps=1, dy_step=140)
                continue

            # 5. The line ends at the feet: settle it with short probe steps, then act on `end_policy`.
            past_end = (
                view.gap_behind_px is not None
                and view.gap_behind_px > line_route.END_ON_TILE_GAP_PX
                and (view.behind_capped or blind_probes >= line_route.BLIND_PROBE_MAX)
            )
            if (
                view.rail_x is not None
                and past_end
                and view.ahead_px < line_route.LEG_GOES_ON_PX
                and back_steps < 3
            ):
                back_steps += 1
                _back_onto_end(view)
                continue
            if not end_confirmed and blind_probes < line_route.BLIND_PROBE_MAX:
                blind_probes += 1
                _walk("forward", line_route.END_PROBE_S)
                moved = fwd_speed * max(0.0, line_route.END_PROBE_S - dead_s) + line_route.WALK_GLIDE_PX
                pending_progress_px += moved
                after = line_route._settled_line_view(runtime, observe)
                if after is None:
                    continue
                if (
                    after.rail_x is not None
                    and not after.under_feet
                    and after.gap_behind_px is not None
                    and after.behind_capped
                ):
                    _back_onto_end(after)
                    runtime.log("白线在此结束：多走一步脚下已没有线，退回到最后一格。", detail=True)
                elif after.rail_x is None:
                    _walk("backward", tc.BACKWARD_TURN_S + max(0.0, line_route.END_PROBE_S - dead_s))
                    pending_progress_px -= fwd_speed * max(0.0, line_route.END_PROBE_S - dead_s)
                    end_confirmed = True
                continue

            runtime.log(f"终点判定：{line_route._view_log(view)}", detail=True)
            if cfg.end_policy == "bounce" and laps < BOUNCE_MAX_LAPS and cfg.align_camera:
                laps += 1
                runtime.log(f"已沿白线走到尽头，掉头沿原路往回巡第 {laps} 趟。")
                line_route._turn_quarter(runtime, adapter, 2)
                _new_leg()
                schedule.since_px = 0.0
                continue
            runtime.log(
                f"已沿白线走到路线尽头，巡线自动钓鱼完成（共巡 {schedule.spots} 个钓位）。"
            )
            return FishingLineResult(True, "route_end", casts, catches, schedule.spots, food_eaten, grid_steps)

        if runtime.stopped:
            stop_reason = "手动停止"
            return FishingLineResult(False, "stopped", casts, catches, schedule.spots, food_eaten, grid_steps)
        runtime.log(f"已达到单趟最大步数保护上限（{STEP_CAP} 步），巡线自动钓鱼停止。")
        return FishingLineResult(True, "max_steps_reached", casts, catches, schedule.spots, food_eaten, grid_steps)
    finally:
        adapter.release()
        stats.finish(
            status=(
                "stopped"
                if (runtime.stopped or stop_reason == "手动停止")
                else ("interrupted" if network_error_reason else "completed")
            ),
            stop_reason=network_error_reason or stop_reason or ("手动停止" if runtime.stopped else ""),
            casts=casts,
            catches=catches,
            gold_catches=0,
            eats=food_eaten,
            timeouts=0,
            fish=harvest,
            meta={
                "line_route": True,
                "spots": schedule.spots,
                "spot_trigger": cfg.spot_trigger,
                "spot_casts": cfg.spot_casts,
                "end_policy": cfg.end_policy,
                "target_quality": cfg.target_quality,
                **stop_ctrl.stats_meta(),
            },
        )
        if runtime.stopped and casts > 0:
            runtime.log(_summary("已停止"), after_stop=True)
        set_line_light(LineLight())


@agent_action("maapetit.fishing_line")
class FishingLineAction(CustomAction):
    """Walk the white line around the pond and fish at every spot along it."""

    def run(self, context, argv):
        runtime = Runtime(context)
        vision = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        params = parse_custom_param(argv.custom_action_param)
        cfg = parse_config(params)
        stop_policy = parse_fishing_stop_policy(params, mode="coastal")
        if stop_policy.is_invalid_custom:
            runtime.log("已启用自定义停止条件，但未设置有效的钓获条数或最长执行时长，巡线自动钓鱼安全停止。")
            return False
        network_guard = NetworkReconnectGuard.from_context(context, params=params)
        adapter = runtime._foreground_input()
        runtime.log(
            f"巡线自动钓鱼启动（{stop_policy.startup_target_note()}，"
            f"抛竿蓄力 {cfg.cast_hold:.2f}s，"
            f"{'鱼影自动瞄准' if (cfg.auto_aim and CoastalVision().reticle_ready) else '固定时长盲抛'}）……"
        )
        result = run_fishing_line(
            runtime,
            adapter,
            vision,
            cfg,
            stop_policy,
            network_guard=network_guard,
        )
        return bool(result.ok)
