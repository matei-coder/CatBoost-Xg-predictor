from __future__ import annotations

import math
from typing import Any, Mapping


PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_CENTER_Y = PITCH_WIDTH / 2.0
GOAL_WIDTH = 8.0
LEFT_POST_Y = GOAL_CENTER_Y - GOAL_WIDTH / 2.0
RIGHT_POST_Y = GOAL_CENTER_Y + GOAL_WIDTH / 2.0

NUMERIC_FEATURES = [
    "x",
    "y",
    "distance",
    "angle",
    "keeper_x",
    "keeper_y",
    "keeper_distance_to_goal_center",
    "defenders_in_cone",
    "under_pressure",
    "one_on_one",
    "first_time",
]

CATEGORICAL_FEATURES = [
    "body_part",
    "technique",
    "play_pattern",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _nested_name(value: Any, default: str = "unknown") -> str:
    if isinstance(value, Mapping):
        raw = value.get("name") or value.get("type") or value.get("id")
    else:
        raw = value
    if raw is None or raw == "":
        return default
    return str(raw)


def _boolish(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value != 0)
    if isinstance(value, str):
        return int(value.strip().lower() in {"1", "true", "yes", "y"})
    return 0


def _coerce_location(payload: Mapping[str, Any]) -> tuple[float, float]:
    location = payload.get("location")
    if isinstance(location, (list, tuple)) and len(location) >= 2:
        return float(location[0]), float(location[1])

    shot = payload.get("shot")
    if isinstance(shot, Mapping):
        shot_location = shot.get("location")
        if isinstance(shot_location, (list, tuple)) and len(shot_location) >= 2:
            return float(shot_location[0]), float(shot_location[1])

    x = payload.get("x", payload.get("start_x", payload.get("shot_x", 96.0)))
    y = payload.get("y", payload.get("start_y", payload.get("shot_y", 40.0)))
    return float(x), float(y)


def _angle_to_goal(x: float, y: float) -> float:
    dx = max(PITCH_LENGTH - x, 0.01)
    left = math.atan2(LEFT_POST_Y - y, dx)
    right = math.atan2(RIGHT_POST_Y - y, dx)
    return abs(right - left)


def _extract_shot_mapping(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    shot = payload.get("shot")
    return shot if isinstance(shot, Mapping) else {}


def _distance_to_shot_line(px: float, py: float, shot_x: float, shot_y: float) -> float:
    ax, ay = shot_x, shot_y
    bx, by = PITCH_LENGTH, GOAL_CENTER_Y
    abx = bx - ax
    aby = by - ay
    denom = (abx * abx) + (aby * aby)
    if denom <= 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (((px - ax) * abx) + ((py - ay) * aby)) / denom))
    closest_x = ax + t * abx
    closest_y = ay + t * aby
    return math.hypot(px - closest_x, py - closest_y)


def _defensive_pressure_from_positions(positions: Any, x: float, y: float) -> tuple[float | None, float | None, float | None]:
    if not isinstance(positions, list):
        return None, None, None

    keeper_x: float | None = None
    keeper_y: float | None = None
    pressure = 0.0
    lane_width = max(5.0, abs(y - GOAL_CENTER_Y) * 0.45 + 4.0)
    shot_depth = max(PITCH_LENGTH - x, 0.01)

    for item in positions:
        if not isinstance(item, Mapping):
            continue
        try:
            px = float(item.get("x"))
            py = float(item.get("y"))
        except (TypeError, ValueError):
            continue

        item_type = str(item.get("type", "")).lower()
        if item_type == "keeper":
            keeper_x = px
            keeper_y = py
            continue
        if item_type != "defender":
            continue
        if px < x or px > PITCH_LENGTH:
            continue

        lateral_distance = _distance_to_shot_line(px, py, x, y)
        lane_factor = max(0.0, 1.0 - (lateral_distance / lane_width))
        if lane_factor <= 0:
            continue
        depth_progress = max(0.0, min(1.0, (px - x) / shot_depth))
        depth_factor = 0.65 + (0.35 * (1.0 - depth_progress))
        pressure += lane_factor * depth_factor

    return keeper_x, keeper_y, round(pressure, 3)


def _keeper_and_defender_features(shot: Mapping[str, Any], payload: Mapping[str, Any], x: float, y: float) -> dict[str, float]:
    keeper_x = payload.get("keeper_x", payload.get("keeperX"))
    keeper_y = payload.get("keeper_y", payload.get("keeperY"))
    defenders_in_cone = payload.get("defenders_in_cone", payload.get("defendersInCone"))
    position_keeper_x, position_keeper_y, position_pressure = _defensive_pressure_from_positions(payload.get("positions"), x, y)
    if position_keeper_x is not None:
        keeper_x = position_keeper_x
    if position_keeper_y is not None:
        keeper_y = position_keeper_y
    if position_pressure is not None:
        defenders_in_cone = position_pressure

    freeze_frame = shot.get("freeze_frame")
    if isinstance(freeze_frame, list):
        defender_count = 0
        for player in freeze_frame:
            if not isinstance(player, Mapping):
                continue
            location = player.get("location")
            if not isinstance(location, (list, tuple)) or len(location) < 2:
                continue

            position_name = _nested_name(player.get("position"), default="").lower()
            is_teammate = bool(player.get("teammate"))
            px, py = float(location[0]), float(location[1])

            if "goalkeeper" in position_name and not is_teammate:
                keeper_x = px
                keeper_y = py

            between_shot_and_goal = x <= px <= PITCH_LENGTH
            near_goal_channel = abs(py - GOAL_CENTER_Y) <= max(5.0, abs(y - GOAL_CENTER_Y) + 4.0)
            if not is_teammate and "goalkeeper" not in position_name and between_shot_and_goal and near_goal_channel:
                defender_count += 1

        if defenders_in_cone is None:
            defenders_in_cone = defender_count

    if keeper_x is None:
        keeper_x = 120.0
    if keeper_y is None:
        keeper_y = GOAL_CENTER_Y
    if defenders_in_cone is None:
        defenders_in_cone = 0

    keeper_x = float(keeper_x)
    keeper_y = float(keeper_y)
    return {
        "keeper_x": keeper_x,
        "keeper_y": keeper_y,
        "keeper_distance_to_goal_center": math.hypot(PITCH_LENGTH - keeper_x, GOAL_CENTER_Y - keeper_y),
        "defenders_in_cone": float(defenders_in_cone),
    }


def features_from_shot_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Create the model feature row from StatsBomb events or frontend shot JSON."""
    shot = _extract_shot_mapping(payload)
    x, y = _coerce_location(payload)
    dx = PITCH_LENGTH - x
    dy = GOAL_CENTER_Y - y

    body_part = payload.get("body_part", shot.get("body_part"))
    technique = payload.get("technique", shot.get("technique"))
    play_pattern = payload.get("play_pattern", payload.get("playPattern"))

    features = {
        "x": x,
        "y": y,
        "distance": math.hypot(dx, dy),
        "angle": _angle_to_goal(x, y),
        "body_part": _nested_name(body_part),
        "technique": _nested_name(technique),
        "play_pattern": _nested_name(play_pattern),
        "under_pressure": _boolish(payload.get("under_pressure", payload.get("underPressure"))),
        "one_on_one": _boolish(payload.get("one_on_one", shot.get("one_on_one", payload.get("oneOnOne")))),
        "first_time": _boolish(payload.get("first_time", shot.get("first_time", payload.get("firstTime")))),
    }
    features.update(_keeper_and_defender_features(shot, payload, x, y))
    return features


def goal_target_from_event(event: Mapping[str, Any]) -> int:
    shot = _extract_shot_mapping(event)
    outcome = _nested_name(shot.get("outcome"), default="").lower()
    return int(outcome == "goal")


def is_shot_event(event: Mapping[str, Any]) -> bool:
    event_type = _nested_name(event.get("type"), default="").lower()
    return event_type == "shot" and isinstance(event.get("shot"), Mapping)


def baseline_xg(features: Mapping[str, Any]) -> float:
    """Deterministic fallback calibrated to plausible shot difficulty."""
    distance = float(features.get("distance", 24.0))
    angle = float(features.get("angle", 0.2))
    under_pressure = float(features.get("under_pressure", 0))
    one_on_one = float(features.get("one_on_one", 0))
    first_time = float(features.get("first_time", 0))
    defenders_in_cone = float(features.get("defenders_in_cone", 0))
    keeper_distance = float(features.get("keeper_distance_to_goal_center", 0))
    body_part = str(features.get("body_part", "unknown")).lower()

    logit = -1.35
    logit += 2.7 * angle
    logit -= 0.095 * distance
    logit -= 0.45 * under_pressure
    logit += 0.75 * one_on_one
    logit -= 0.2 * first_time
    logit -= 0.08 * defenders_in_cone
    logit += 0.04 * keeper_distance
    if "head" in body_part:
        logit -= 0.55
    elif "foot" in body_part:
        logit += 0.08

    xg = 1.0 / (1.0 + math.exp(-logit))
    return round(max(0.01, min(0.95, xg)), 4)
