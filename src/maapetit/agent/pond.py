"""Water-facing pursuit of a continuous printed line around freshwater ponds."""
from __future__ import annotations

from concurrent.futures import Executor, Future
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin

import cv2
import numpy as np

from . import tree_chopping_line as lighting
from .coastal_ai import get_fish_detector
from .coastal_vision import FishShadow, _fish_hud_mask
from .img_types import Frame
from .tree_chopping_line import LINE_FLANK_PX, LINE_TOPHAT_KERNEL_PX, LINE_TOPHAT_MIN, detect_route_line, segment_line_route
from .tree_chopping_vision import PLAYER_TILE_CENTER_XY

Vector = tuple[float, float]

# Estimated reach in ground-plane pixels at 720p and maximum downward pitch.
CAST_RADIUS = 375.0
CAST_LIMIT = 0.8 * CAST_RADIUS
EMPTY_CHECKS = 3


def prepare_pitch(runtime, adapter, *, auto: bool) -> bool:
    from .action.tree_chopping import _pitch_to_top_down
    from .navigation.pitch_control import PitchControlConfig, PitchController

    if runtime.stopped:
        return False
    if auto:
        runtime.log("正在校准俯仰范围，镜头将上下移动一次，请勿移动鼠标。")
        controller = PitchController.from_runtime(runtime, adapter, config=PitchControlConfig(max_limit_steps=32))
        result = controller.set_pitch(0.0)
        if runtime.stopped:
            return False
        if result.succeeded:
            runtime.log(f"已回到最大俯视角，校准用时 {result.elapsed_s:.1f} 秒。")
            return True
        # Respect an inverted axis if calibration succeeded but anchoring failed.
        sign = controller.calibration.mouse_down_sign if controller.calibration else 1
        runtime.log("未确认俯视极限，改用固定步长调整镜头。")
        _pitch_to_top_down(runtime, adapter, dy_step=200 * sign)
    else:
        _pitch_to_top_down(runtime, adapter)
    return not runtime.stopped


def pond_fish(frame: Frame) -> list[FishShadow]:
    """The coastal water mask excludes constructed ponds. Use the model directly."""
    model = get_fish_detector()
    if model is None:
        return []
    hits = model.detect(frame, hud_mask=_fish_hud_mask(frame), conf_fish=0.42, conf_gold=0.42)
    return [
        FishShadow(h.cx, h.cy, h.area_px, h.confidence, h.box, h.dist_to_player,
                   h.is_gold, "ai_gold" if h.is_gold else "ai_fish")
        for h in hits if 65 <= h.dist_to_player <= 610
    ]


def empty_drop(frame: Frame, drop: tuple[int, int]) -> bool:
    """Only count a miss when the landing area is visible and the detector is available."""
    model = get_fish_detector()
    if model is None or not model.ready:
        return False
    x, y = drop
    roi = frame[max(0, y-95):y+95, max(0, x-95):x+95]
    if not roi.size:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if gray.mean() < 32 or gray.std() < 4:
        return False
    # The camera can settle after casting. Even a weak detection overlapping
    # the landing area is a reason to keep waiting, including clustered fish.
    def nearby(image: Frame) -> bool:
        hits = model.detect(image, hud_mask=None, conf_fish=0.28, conf_gold=0.28)
        for hit in hits:
            left, top, width, height = hit.box
            dx = max(left-x, x-left-width, 0)
            dy = max(top-y, y-top-height, 0)
            if hypot(dx, dy) <= 95:
                return True
        return False

    if nearby(frame):
        return False
    # Recheck darker water at a second exposure before declaring it empty.
    if gray.mean() < 110 and nearby(cv2.convertScaleAbs(frame, alpha=1.8)):
        return False
    return True


@dataclass
class PondEscapeWatch:
    """One outstanding inference per cast. Never queue old frames behind a slow model."""
    drop: tuple[int, int] | None
    pool: Executor
    pending: Future[bool] | None = None
    last_sample: float = -1.0
    misses: int = 0

    def reset(self) -> None:
        if self.pending is not None:
            self.pending.cancel()
        self.pending = None
        self.misses = 0

    def check(self, frame: Frame, now: float, start: float) -> bool:
        if self.drop is None or now - start < 1.8:
            return False
        if self.pending is not None:
            if not self.pending.done():
                return False
            empty = self.pending.result()
            self.pending = None
            self.misses = self.misses + 1 if empty and now - self.last_sample < 1.5 else 0
            if self.misses >= EMPTY_CHECKS:
                return True
        if now - self.last_sample >= 0.30:
            if now - self.last_sample >= 1.5:
                self.misses = 0
            self.last_sample = now
            self.pending = self.pool.submit(empty_drop, frame.copy(), self.drop)
        return False


def fish_offset(fish: FishShadow, direction: Vector) -> Vector:
    """Distance along the path and signed distance across it, in ground-plane pixels."""
    x, y = PLAYER_TILE_CENTER_XY
    dx, dy = (fish.cx - x) / 1.22, fish.cy - y
    u, v = direction
    return dx*u + dy*v, dy*u - dx*v


def ready_to_cast(fish: FishShadow, direction: Vector) -> bool:
    return hypot(*fish_offset(fish, direction)) <= CAST_LIMIT


def castable_fish(frame: Frame) -> list[FishShadow]:
    """Apply the same reach limit to the final reticle check."""
    return [fish for fish in pond_fish(frame) if ready_to_cast(fish, (0, -1))]


def shaded_rail(frame: Frame) -> Frame:
    """Recover dim cyan and white paint only where a thin bright ridge has soil on both sides."""
    line, soil, hsv = segment_line_route(frame)
    cyan = cv2.inRange(hsv, (88, 56, 130), (118, 184, 255))
    # At maximum pitch the lower part of the road fades to grey-green.
    # Only extend the white range below the feet, outside the corner HUD.
    lower = hsv[465:, 320:960]
    cyan[465:, 320:960] = cv2.bitwise_or(
        cyan[465:, 320:960], cv2.inRange(lower, (0, 0, 118), (179, 68, 255)),
    )
    kernel = np.ones((LINE_TOPHAT_KERNEL_PX, LINE_TOPHAT_KERNEL_PX), np.uint8)
    ridge = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, kernel)
    k = LINE_FLANK_PX
    flank = np.zeros_like(soil)
    for shape in ((1, k), (k, 1)):
        brush = np.ones(shape, np.uint8)
        before = cv2.dilate(soil, brush, anchor=(0, 0))
        after = cv2.dilate(soil, brush, anchor=(shape[1]-1, shape[0]-1))
        flank = cv2.bitwise_or(flank, cv2.bitwise_and(before, after))
    weak = ridge < LINE_TOPHAT_MIN
    weak[465:, 320:960] = ridge[465:, 320:960] < 30
    cyan[weak | (flank == 0)] = 0
    return cv2.bitwise_or(line, cyan)


def next_heading(mask: Frame, previous: Vector) -> Vector | None:
    """Follow the outgoing crossing of a ring around the avatar, ignoring the incoming arc."""
    x, y = PLAYER_TILE_CENTER_XY
    r = 215
    patch = mask[y-r:y+r+1, x-r:x+r+1]
    # The head and equipped tool obscure the near line. Sample beyond the head.
    # Ignore bright hair, clothes and the rod, even if they touch the road.
    patch = patch.copy()
    patch[r-150:r+48, r-47:r+47] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    candidates = []
    for i in range(1, count):
        if max(stats[i, 2:4]) < 48 or stats[i, cv2.CC_STAT_AREA] < 200:
            continue
        yy, xx = np.nonzero(labels == i)
        dx, dy = xx - r, yy - r
        dist = np.hypot(dx, dy)
        if dist.min() > 164:
            continue
        radius = np.where((dy < -95) & (np.abs(dx) < 65), 157, 125)
        band = (dist > radius - 21) & (dist < radius + 36)
        if band.sum() < 30:
            continue
        # Split crossings even when the line stays visible beneath the character.
        ring = np.zeros_like(patch)
        ring[yy[band], xx[band]] = 255
        _, _, parts, centres = cv2.connectedComponentsWithStats(ring)
        for part, (cx, cy) in zip(parts[1:], centres[1:]):
            if part[cv2.CC_STAT_AREA] < 55:
                continue
            vx, vy = (cx-r) / 1.22, cy-r
            length = hypot(vx, vy)
            if length < 65:
                continue
            unit = float(vx/length), float(vy/length)
            score = unit[0]*previous[0] + unit[1]*previous[1]
            candidates.append((score, unit))
    if candidates:
        score, unit = max(candidates)
        # After overshooting a bend both exits can lie behind the avatar.
        # Accept the sharper turn only when the incoming branch is distinct.
        if score > -0.18 or (score > -0.72 and any(
            other < -0.78 and unit[0]*vx + unit[1]*vy < 0.55
            for other, (vx, vy) in candidates
        )):
            return unit
    # A tree can hide a straight section. Require road evidence on BOTH
    # sides of the player, aligned with the last measured direction.
    yy, xx = np.nonzero(mask)
    u, v = previous
    # After a camera turn, rails can be diagonal. Estimate the continuation
    # from both visible segments instead of extending a steering correction.
    dx, dy = (xx-x)/1.22, yy-y
    along = dx*u + dy*v
    cross = dy*u - dx*v
    corridor = np.abs(cross) < (45 + 0.38*np.abs(along))
    ahead = corridor & (along > 140) & (along < 560)
    behind = corridor & (along < -90) & (along > -550)
    if ahead.sum() > 320 and behind.sum() > 320:
        ax, ay = float(np.median(dx[ahead])), float(np.median(dy[ahead]))
        bx, by = float(np.median(dx[behind])), float(np.median(dy[behind]))
        length = hypot(ax, ay)
        if abs(ax*by-ay*bx) / hypot(ax-bx, ay-by) < 62:
            return ax/length, ay/length
    # A facing tap or camera change can leave a continuous rail almost
    # perpendicular to the remembered heading. Recover its local tangent
    # only if it extends well past the feet in both directions.
    near = dx*dx + dy*dy < 180**2
    if near.sum() >= 900:
        points = np.column_stack((dx[near], dy[near])).astype(np.float32)
        vx, vy, cx, cy = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        if vx*u + vy*v < 0:
            vx, vy = -vx, -vy
        along = points @ np.array([vx, vy])
        across = points @ np.array([-vy, vx])
        offset = float(cy*vx-cx*vy)
        if (abs(offset) < 85 and np.percentile(np.abs(across-offset), 90) < 14 and vx*u + vy*v > 0.06
                and (along < -95).sum() > 240 and (along > 95).sum() > 240):
            length = hypot(135, offset)
            return float(135*vx-offset*vy)/length, float(135*vy+offset*vx)/length
    return None


def _water_mask(sample: Frame) -> Frame:
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (83, 68, 32), (121, 255, 255))
    # Sunlit pond water can shift to H=65. Require a cyan component to
    # distinguish it from grass and the green banks under the same light.
    green = cv2.inRange(hsv, (65, 60, 32), (82, 255, 205))
    b, g, r = cv2.split(sample)
    green[(cv2.subtract(b, r) < 8) | (cv2.subtract(g, b) > 62)] = 0
    return cv2.bitwise_or(blue, green)


def cancel_bank(frame: Frame) -> str:
    """Choose a dry lane in the current casting view, away from the HUD and avatar."""
    scores = {}
    for lane, cx in (("down", 640), ("left", 300), ("right", 980)):
        patch = frame[520:650:3, cx-90:cx+90:3]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Dirt, sand and grass. Shadowed or unknown pixels alone are not evidence of land.
        ground = cv2.inRange(hsv, (5, 28, 32), (79, 255, 255))
        water = _water_mask(patch)
        ground[water != 0] = 0
        scores[lane] = (cv2.countNonZero(ground) - cv2.countNonZero(water)) / ground.size
    best = max(scores, key=lambda lane: scores[lane])
    if scores[best] < 0.25 or scores["down"] >= scores[best] - 0.12:
        return "down"
    return best


def water_turn(frame: Frame, direction: Vector, sighting: FishShadow | None = None) -> float:
    """Measure blue and green water on both sides of the rail, including behind the avatar."""
    sample = frame[90:710:5, 190:1090:5]
    yy, xx = np.nonzero(_water_mask(sample))
    dx, dy = (xx*5 - 450)/1.22, yy*5 - 360
    u, v = direction
    along = dx*u + dy*v
    across = dy*u - dx*v
    near = (np.abs(along) < 190) & (np.abs(across) < 350)
    right = np.count_nonzero(near & (across > 90))
    left = np.count_nonzero(near & (across < -90))
    if min(right, left) >= 460 and max(right, left) < 1.45 * min(right, left):
        return 0.0
    if max(right, left) < 460:
        if sighting is None or sighting.peak_contrast < 0.70:
            return 0.0
        ahead, lateral = fish_offset(sighting, direction)
        if abs(lateral) < 110 or abs(ahead) > abs(lateral):
            return 0.0
        side = 1 if lateral > 0 else -1
    else:
        side = 1 if right > left else -1
    # Screen coordinates are y-down. Turn toward the water-facing normal.
    angle = degrees(atan2(-side*v, -side*u))
    return max(-95.0, min(95.0, angle)) if abs(angle) > 48 else 0.0


def rotate_heading(direction: Vector, angle: float) -> Vector:
    a = radians(angle)
    x, y = direction
    return x*cos(a) + y*sin(a), y*cos(a) - x*sin(a)


def marker_distance(frame: Frame, heading: Vector) -> float | None:
    """Find a sand tile ahead with a white stripe ending on its near side."""
    x, y = PLAYER_TILE_CENTER_XY
    u, v = heading
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sand = cv2.inRange(hsv, (14, 85, 165), (27, 195, 255))
    sand = cv2.bitwise_or(sand, cv2.inRange(hsv, (20, 85, 105), (27, 165, 164)))
    sand = cv2.morphologyEx(sand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    distances = []
    for contour in cv2.findContours(sand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour) < 900:
            continue
        (cx, cy), sides, _ = cv2.minAreaRect(contour)
        a, b = sorted(sides)
        if a < 25 or b > 140 or b > 2.65*a or cv2.contourArea(contour) < 0.65*a*b:
            continue
        dx, dy = (cx-x)/1.22, cy-y
        distance = dx*u + dy*v
        if not 65 < distance < 350 or abs(dx*v - dy*u) > 55:
            continue
        patch = hsv[round(cy)-9:round(cy)+9, round(cx)-9:round(cx)+9, 2]
        if patch.std() > 15 or (abs(cx-x) < 62 and 290 < cy < 455):
            continue
        # Use the raw stripe here. The route mask hides pixels near the avatar.
        length = hypot(dx, dy)
        for offset in range(20, 82, 6):
            px, py = round(cx-1.22*dx*offset/length), round(cy-dy*offset/length)
            roi = hsv[max(0, py-7):py+8, max(0, px-10):px+11]
            if np.count_nonzero((roi[:, :, 1] < 62) & (roi[:, :, 2] > 125)) >= 48:
                distances.append(distance)
                break
    return min(distances, default=None)


def approach_line(frame: Frame, mask: Frame, heading: Vector | None = None) -> tuple[Vector, float] | None:
    """Find a nearby continuous stripe with a visible ground corridor to it."""
    x, y = PLAYER_TILE_CENTER_XY
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1, count):
        left, top, w, h, area = map(int, stats[i])
        if max(w, h) < 75 or area < 350:
            continue
        yy, xx = np.nonzero(labels[top:top+h, left:left+w] == i)
        dx, dy = (xx+left-x)/1.22, yy+top-y
        radii = np.hypot(dx, dy)
        j = int(np.argmin(radii))
        if radii[j] <= 55:
            return None
        if heading is not None:
            u, v = heading
            # A stripe ending directly behind us is often the entry to a ramp.
            # Only correct a lateral displacement, preserving travel direction.
            if abs(dx[j]*v - dy[j]*u) < 50 or np.ptp(dx*u + dy*v) < 50:
                continue
        distance = float(radii[j])
        vector = float(dx[j]/distance), float(dy[j]/distance)
        candidates.append((distance, vector))
    for distance, vector in sorted(candidates):
        if clear_approach(frame, vector, distance):
            return vector, distance
    return None


def clear_approach(frame: Frame, vector: Vector, distance: float) -> bool:
    x, y = PLAYER_TILE_CENTER_XY
    u, v = vector
    # Sample the intervening terrain. Do not infer a crossing past water,
    # exposed cliff faces or a foreground obstruction.
    for t in np.arange(42, distance - 12, 12):
        cx, cy = round(x + 1.22*u*t), round(y + v*t)
        if abs(cx-x) < 38 and y-145 < cy < y+35:
            continue
        patch = frame[max(0, cy-10):cy+11, max(0, cx-10):cx+11]
        ground = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (8, 35, 32), (76, 255, 255))
        if cv2.countNonZero(_water_mask(patch)) > 60 or cv2.countNonZero(ground) < 220:
            return False
    return True


def clear_runway(mask: Frame, direction: Vector, *, extended: bool = False) -> bool:
    """Only lengthen a stride when the line continues beyond the steering sample."""
    x, y = PLAYER_TILE_CENTER_XY
    dx, dy = direction
    for distance in ((165, 210, 255, 300) if extended else (165, 210)):
        cx, cy = round(x + dx * distance * 1.22), round(y + dy * distance)
        if not (32 <= cy < mask.shape[0]-32 and 32 <= cx < mask.shape[1]-32):
            return False
        patch = mask[cy-32:cy+33, cx-32:cx+33]
        if cv2.countNonZero(patch) < 70:
            return False
    return True


def walk(adapter, vector: Vector, *, run: bool = False, face_only: bool = False, short: bool = False, extended: bool = False) -> None:
    from .action.tree_chopping import _release_binding

    x, y = vector
    major, minor = sorted(
        [(abs(x), "right" if x > 0 else "left"), (abs(y), "backward" if y > 0 else "forward")],
        reverse=True,
    )
    adapter.check()
    key = adapter.bindings.get(major[1])
    side = adapter.bindings.get(minor[1])
    duration = 0.13 if face_only else (0.20 if short else 0.31)
    if run:
        duration = 0.62 if extended else 0.46
    diagonal = duration * minor[0] / major[0] if minor[0] > 0.13 else 0.0
    sprint = adapter.bindings.get("sprint") if run else None
    adapter._down(key)
    try:
        if sprint:
            adapter.wait(0.055, restore=False)
            adapter._down(sprint)
        if diagonal:
            adapter._down(side)
            try:
                adapter.wait(diagonal, restore=False)
            finally:
                _release_binding(adapter, side)
        if diagonal < duration:
            adapter.wait(duration - diagonal, restore=False)
    finally:
        try:
            if sprint:
                _release_binding(adapter, sprint)
        finally:
            _release_binding(adapter, key)


def canopy_crossing(frame: Frame, mask: Frame, heading: Vector, *, starting: bool = False) -> Vector | None:
    """Join two collinear stripe ends only across a visible leafy gap."""
    x, y = PLAYER_TILE_CENTER_XY
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ends = []
    for i, (left, top, w, h, area) in enumerate(stats[1:], 1):
        if area < 400 or max(w, h) < 70:
            continue
        yy, xx = np.nonzero(labels[top:top+h, left:left+w] == i)
        points = np.column_stack((xx+left-x, yy+top-y)).astype(np.float32)
        start = points[np.argmin(np.sum(points**2, axis=1))]
        if np.linalg.norm(start) > 490:
            continue
        local = points[np.sum((points-start)**2, axis=1) < 115**2]
        if len(local) < 350:
            continue
        vx, vy, cx, cy = cv2.fitLine(local, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        axis = np.array([vx, vy])
        if np.std(local @ np.array([-vy, vx])) > 12:
            continue
        center = np.array([cx, cy])
        ends.append((center + axis * ((start-center) @ axis), axis))

    for a, axis in ends:
        for b, other in ends:
            gap = b-a
            length = float(np.linalg.norm(gap))
            if not 125 < length < 500:
                continue
            unit = gap / length
            if min(abs(axis @ unit), abs(other @ unit)) < 0.96:
                continue
            normal = np.array([-unit[1], unit[0]])
            offset = float(a @ normal)
            if abs(offset) > 85 or a @ unit > 90 or b @ unit < 30:
                continue
            dx, dy = float(unit[0])/1.22, float(unit[1])
            norm = hypot(dx, dy)
            alignment = (dx*heading[0]+dy*heading[1])/norm
            if alignment < 0.65 and not (starting and abs(alignment) < 0.35 and dx > 0):
                continue
            # Check a strip between the endpoints. Grass, a plain gap or
            # reflections on water are insufficient evidence for a crossing.
            samples = (np.linspace(a, b, 80)[:, None, :] + [x, y]
                       + np.arange(-24, 25, 3)[None, :, None]*normal)
            xx, yy = np.rint(samples).astype(int).transpose(2, 0, 1)
            strip = frame[yy.clip(0, 719), xx.clip(0, 1279)]
            hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
            leaves = cv2.inRange(hsv, (30, 65, 24), (78, 255, 190))
            if cv2.countNonZero(leaves) < 0.45*leaves.size or hsv[:, :, 2].std() < 17:
                continue
            if cv2.countNonZero(_water_mask(strip)) > 0.12*leaves.size:
                continue
            # Correct sideways gradually while still advancing past the trunk.
            goal = unit*170 + normal*offset
            dx, dy = float(goal[0])/1.22, float(goal[1])
            norm = hypot(dx, dy)
            return dx/norm, dy/norm
    return None


def canopy_ahead(frame: Frame, heading: Vector) -> bool:
    """Flowering crowns cover the stripe even when the distant road is off screen."""
    x = int(640 + 205*heading[0])
    y = int(450 + 170*heading[1])
    hsv = cv2.cvtColor(frame[y-105:y+100, x-115:x+115], cv2.COLOR_BGR2HSV)
    leaves = cv2.inRange(hsv, (35, 70, 24), (88, 255, 164))
    blooms = cv2.inRange(hsv, (17, 95, 100), (35, 255, 255))
    edges = cv2.Canny(hsv[:, :, 2], 40, 90)
    return (cv2.countNonZero(leaves) > 18000 and cv2.countNonZero(blooms) > 350
            and cv2.countNonZero(edges) > 1950)


def lower_exit(frame: Frame) -> Vector | None:
    """Short shaded line emerging below a canopy, clipped by the bottom edge."""
    roi = frame[650:720, 570:710]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (93, 25, 140), (119, 130, 255))
    _, _, stats, centres = cv2.connectedComponentsWithStats(blue)
    for (_, _, width, height, area), (cx, _) in zip(stats[1:], centres[1:]):
        if 6 <= width <= 42 and height >= 30 and area > 260:
            dx = (float(cx) - 70) / 280
            norm = hypot(dx, 1)
            return dx / norm, 1 / norm
    return None


@dataclass
class PondPatrol:
    heading: Vector = (0.0, -1.0)
    closed: bool = True
    marked: bool = False
    attempts: int = 0
    lost: int = 0
    hud_misses: int = 0
    steps: int = 0
    last_catches: int = 0
    previous_scene: Frame | None = None
    stalled: int = 0
    probes: int = 0
    crossing_steps: int = 0
    last_turn: int = -10
    last_camera: int = -10
    retry_view: bool = False
    last_reaim_step: int = -1
    straight: int = 0
    approach_steps: int = 0
    slow_until: int = -1
    misses: int = 0
    target: FishShadow | None = None
    skipped: FishShadow | None = None
    last_cancel_step: int = -10
    resume_aim_step: int = 0
    sunrise: float = lighting.GAME_DEFAULT_SUNRISE_H
    sunset: float = lighting.GAME_DEFAULT_SUNSET_H

    def read_line(self, frame: Frame) -> tuple[Frame, Vector | None, bool]:
        previous = lighting.current_line_light()
        try:
            lighting.set_line_light(lighting.line_light(lighting.game_hour_now(), self.sunrise, self.sunset))
            mask = detect_route_line(frame)
            direction = next_heading(mask, self.heading)
            if direction is not None:
                return mask, direction, False
            mask = cv2.bitwise_or(mask, shaded_rail(frame))
            return mask, next_heading(mask, self.heading), True
        finally:
            lighting.set_line_light(previous)

    @property
    def rapid(self) -> bool:
        return self.misses >= 2

    def missed(self) -> None:
        if self.target is not None:
            self.misses += 1
            self.attempts = self.misses

    def reset_target(self) -> None:
        self.target = None
        self.misses = 0

    def matches(self, fish: FishShadow) -> bool:
        prev = self.target
        return (prev is not None and prev.is_gold == fish.is_gold
                and hypot(fish.cx-prev.cx, fish.cy-prev.cy) <= 110
                and 0.45 <= fish.area_px / max(1, prev.area_px) <= 2.2)

    def aim_cancelled(self, reason: str | None) -> None:
        if self.target is not None and self.steps - self.last_cancel_step <= 1:
            self.resume_aim_step = self.steps + 3
            self.last_cancel_step = -10
            self.retry_view = False
            self.skipped = None
            self.reset_target()
            return
        if self.target is not None:
            self.last_cancel_step = self.steps
        if reason == "no_reticle" and self.last_reaim_step != self.steps:
            self.retry_view = True
            self.skipped = None
        elif reason in ("out_of_range", "target_lost", "timeout", "on_target_miss"):
            # As in PR #443, move on from an invalid cast. Screen coordinates
            # are only meaningful until the next camera or movement input.
            self.skipped = self.target
            self.reset_target()

    def target_rank(self, fish: FishShadow) -> tuple[bool, float]:
        # Prefer a confirmed difficult fish, then a short correction near the
        # middle of the forward view over a large sideways flick.
        x, y = PLAYER_TILE_CENTER_XY
        distance = hypot((fish.cx-x)/1.22, fish.cy-y)
        return not self.matches(fish), distance + 0.28*abs(fish.cx-x)

    def turn_camera(self, runtime, adapter, direction: Vector, angle: float) -> None:
        from .action.tree_chopping import YAW_PX_PER_DEG, YAW_CAMERA_SETTLE_S
        from .action.tree_chopping_line_route import _drag_yaw

        runtime.log(f"水面在{'右' if angle > 0 else '左'}侧，镜头转动 {abs(angle):.0f}°。")
        _drag_yaw(runtime, adapter, round(angle * YAW_PX_PER_DEG))
        runtime.sleep(YAW_CAMERA_SETTLE_S)
        self.reset_target()
        self.last_camera = self.steps
        self.heading = rotate_heading(direction, angle)
        self.straight = 0

    def advance(self, runtime, adapter, frame: Frame, catches: int) -> FishShadow | None:
        scene = cv2.resize(frame[140:640, 240:1040], (100, 64))
        scene[17:49, 40:60] = 0
        if self.previous_scene is not None:
            difference = cv2.absdiff(scene, self.previous_scene)
            changed = np.count_nonzero(np.max(difference, axis=2) > 22)
            self.stalled = self.stalled + 1 if changed < 90 else 0
            self.previous_scene = None
        if self.stalled >= 5:
            self.lost = 5
            runtime.log("连续移动后画面没有明显变化，检查角色是否受阻。")
            return None
        mask, direction, shaded = self.read_line(frame)
        if shaded and direction:
            runtime.log("已通过暗色路面复查找回白线。", detail=True)
        marker = marker_distance(frame, self.heading) if self.marked else None
        if marker is None:
            crossing = canopy_crossing(frame, mask, self.heading, starting=not self.steps)
            if crossing is not None:
                if self.crossing_steps >= 10:
                    runtime.log("树冠下连续十步未能走出遮挡，停止巡线。")
                    self.lost = 5
                    return None
                self.crossing_steps += 1
                self.steps += 1
                self.heading = crossing
                self.previous_scene = scene
                self.reset_target()
                self.skipped = None
                self.retry_view = False
                self.straight = self.lost = self.approach_steps = self.attempts = self.probes = 0
                runtime.log(f"树冠两侧白线相连，沿原方向穿过（{self.crossing_steps}/10）。", detail=True)
                walk(adapter, crossing)
                runtime.sleep(0.08)
                return None
        self.crossing_steps = 0
        approach = None
        if marker is None:
            approach = approach_line(frame, mask, self.heading if self.steps else None)
        if (self.marked and self.steps and marker is None and approach is None and direction is not None
                and direction[0]*self.heading[0] + direction[1]*self.heading[1] < 0.55):
            # A transverse loop just beyond a missed endpoint must not take over.
            self.lost += 1
            runtime.log("标记路线前方方向突变，暂停复查白线。", detail=True)
            runtime.sleep(0.18)
            return None
        if marker is not None:
            direction = self.heading
            if marker <= 222 and self.steps - self.last_turn >= 3:
                runtime.sleep(0.09)
                fresh = runtime.capture()
                if fresh is None or runtime.stopped:
                    return None
                confirmed = marker_distance(fresh, self.heading)
                if confirmed is None or abs(confirmed - marker) > 35:
                    self.lost += 1
                    return None
                direction = (-self.heading[0], -self.heading[1])
                self.heading = direction
                self.last_turn = self.steps
                self.retry_view = False
                self.reset_target()
                self.straight = self.attempts = self.probes = 0
                runtime.log("连续两帧确认沙土标记，沿原路折返。")
        # The forward sample already steers towards the stripe. Correct a
        # small offset in stride instead of repeatedly tapping sideways.
        trimming = False
        if approach is not None and self.steps and direction is not None and approach[1] < 95:
            toward, _ = approach
            if direction[0]*toward[0] + direction[1]*toward[1] > 0.25:
                trimming = True
                approach = None
        if approach is not None:
            self.skipped = None
            vector, distance = approach
            if self.approach_steps >= 12:
                runtime.log("靠近白线后仍未对齐，请检查路面是否被挡。")
                self.lost = 5
                return None
            self.approach_steps += 1
            self.reset_target()
            self.retry_view = False
            self.attempts = self.probes = self.straight = self.lost = 0
            self.previous_scene = scene
            runtime.log(f"发现附近白线，距离约 {distance:.0f}px，步行靠近（{self.approach_steps}/12）。")
            walk(adapter, vector, short=distance < 95)
            runtime.sleep(0.09)
            return None
        self.approach_steps = 0
        if direction is None and not self.steps and self.last_camera < 0:
            # A restart after casting can leave both visible exits below the feet.
            direction = next_heading(mask, (1.0, 0.0)) or next_heading(mask, (-1.0, 0.0))
        if direction is None:
            # The lower viewport ends only 270 px below the player. Probe
            # briefly if a canopy hides the exit but the incoming rail remains.
            reverse = (-self.heading[0], -self.heading[1])
            back = next_heading(mask, reverse)
            aligned = back and back[0]*reverse[0] + back[1]*reverse[1] > 0.80
            vertical = abs(self.heading[1]) > 0.85
            exit_vector = lower_exit(frame) if self.heading[1] > 0.85 and aligned else None
            if exit_vector:
                direction = exit_vector
                self.probes = 0
            elif self.closed or self.marked:
                if self.steps and self.probes < 6:
                    self.probes += 1
                    direction = self.heading
                    runtime.log(f"白线被挡，保持方向通过（{self.probes}/6）。", detail=True)
            elif (self.steps and self.probes < 4 and (aligned or self.probes)
                  and canopy_ahead(frame, self.heading)):
                direction = self.heading
                self.probes += 1
            elif aligned and self.steps and vertical and self.probes < 2:
                direction = self.heading
                self.probes += 1
            elif back and (aligned or not self.steps) and self.steps - self.last_turn >= 6:
                if self.lost < 2:
                    self.lost += 1
                    runtime.sleep(0.15)
                    return None
                direction = back
                self.heading = back
                self.last_turn = self.steps
                self.probes = 0
                runtime.log("白线前方中断，沿来路折返。")
        else:
            self.probes = 0
        if direction is None:
            self.lost += 1
            runtime.sleep(0.22)
            return None
        self.lost = 0
        if catches > self.last_catches:
            self.reset_target()
            self.last_catches = catches
            self.attempts = 0
        # Check reachable fish before rotating away, including short gaps under trees.
        if self.steps < self.resume_aim_step:
            runtime.log(f"附近连续两次未能抛竿，沿线再走 {self.resume_aim_step-self.steps} 步重新选鱼。", detail=True)
            self.slow_until = self.steps
            seen = []
        else:
            seen = pond_fish(frame)
        blocked = self.skipped
        self.skipped = None
        if blocked is not None:
            seen = [f for f in seen if hypot(f.cx-blocked.cx, f.cy-blocked.cy) > 72]
        if self.retry_view:
            self.retry_view = False
            self.last_reaim_step = self.steps
            # The camera may have shifted after releasing the rod. Reacquire
            # before aiming again; never reuse coordinates across a yaw move.
            retry = min((f for f in seen if self.matches(f)), key=lambda f: f.dist_to_player, default=None)
            angle = water_turn(frame, direction, retry)
            if not angle and retry is not None:
                x, y = PLAYER_TILE_CENTER_XY
                bearing = degrees(atan2((retry.cx - x) / 1.22, y - retry.cy))
                if 18 < abs(bearing) <= 115:
                    angle = max(-75.0, min(75.0, bearing))
            runtime.log("未找到抛竿落点，重新检查水面和人物朝向。", detail=True)
            if angle:
                self.turn_camera(runtime, adapter, direction, angle)
                return None
        approaching = [f for f in seen if fish_offset(f, direction)[0] > 0]
        nearest = min(approaching or seen, key=lambda f: f.dist_to_player, default=None)
        if any(abs(fish_offset(f, direction)[1]) <= CAST_LIMIT + 20
               and hypot(*fish_offset(f, direction)) <= CAST_LIMIT + 95 for f in approaching):
            # Keep walking through a single missed detection while closing in.
            self.slow_until = self.steps + 1
        slow = trimming or self.steps <= self.slow_until or marker is not None
        short = marker is not None or any(
            hypot(*fish_offset(f, direction)) <= CAST_LIMIT + 35 for f in approaching
        )
        if self.attempts < (4 if self.rapid else 2):
            fish = [f for f in seen if ready_to_cast(f, direction)]
            if not fish and nearest is not None:
                runtime.log(
                    f"远处鱼影 ({nearest.cx:.0f}, {nearest.cy:.0f})，地面距离 {hypot(*fish_offset(nearest, direction)):.0f}px，抛竿上限 {CAST_LIMIT:.0f}px，"
                    f"置信度 {nearest.peak_contrast:.2f}，{'减速接近' if slow else '沿线观察'}。",
                    detail=True,
                )
            if fish:
                runtime.sleep(0.04)
                second = runtime.capture()
                if second is not None:
                    confirmed = [b for b in castable_fish(second)
                                 if any(hypot(a.cx-b.cx, a.cy-b.cy) < 55 for a in fish)]
                    if not confirmed and not runtime.stopped:
                        runtime.sleep(0.06)
                        retry = runtime.capture()
                        if retry is not None:
                            confirmed = [b for b in castable_fish(retry)
                                         if any(hypot(a.cx-b.cx, a.cy-b.cy) < 65 for a in fish)]
                    if not confirmed:
                        runtime.log("环线鱼影未通过连续帧复核，继续巡线。", detail=True)
                    if confirmed and not runtime.stopped:
                        self.straight = 0
                        self.attempts += 1
                        target = min(confirmed, key=self.target_rank)
                        if not self.matches(target):
                            self.reset_target()
                        x, y = PLAYER_TILE_CENTER_XY
                        dx, dy = (target.cx - x)/1.22, target.cy - y
                        length = max(1.0, hypot(dx, dy))
                        # A short directional tap faces the rod toward the target.
                        walk(adapter, (dx/length, dy/length), face_only=True)
                        runtime.sleep(0.10)
                        fresh = runtime.capture()
                        if fresh is None or runtime.stopped:
                            return None
                        nearby = [f for f in castable_fish(fresh)
                                  if hypot(f.cx-target.cx, f.cy-target.cy) < 95]
                        self.target = min(
                            nearby, key=lambda f: hypot(f.cx-target.cx, f.cy-target.cy), default=None,
                        )
                        if self.target is None:
                            runtime.log("转身后未在原鱼影附近找到目标，重新观察。", detail=True)
                            self.reset_target()
                        return self.target
        if marker is None and self.steps - self.last_camera >= 4 and not self.probes:
            angle = water_turn(frame, direction, nearest)
            if angle:
                self.turn_camera(runtime, adapter, direction, angle)
                self.attempts = 0
                return None
        self.reset_target()
        stable = direction[0]*self.heading[0] + direction[1]*self.heading[1] > 0.955
        self.straight = self.straight + 1 if stable and not self.probes else 0
        run = (
            not slow and self.straight >= 1 and self.steps - self.last_turn >= 2
            and not self.stalled and clear_runway(mask, direction)
        )
        extended = (
            run and self.closed and self.straight >= 2 and not approaching
            and clear_runway(mask, direction, extended=True)
        )
        self.heading = direction
        self.steps += 1
        self.attempts = 0
        pace = "长直路奔跑" if extended else "奔跑" if run else "小步接近" if short else "步行"
        runtime.log(f"环线第 {self.steps} 步（{pace}），方向 ({direction[0]:.2f}, {direction[1]:.2f})", detail=True)
        self.previous_scene = scene
        walk(adapter, direction, run=run, short=short, extended=extended)
        runtime.sleep(0.10 if slow else 0.05 if run else 0.08)
        return None
