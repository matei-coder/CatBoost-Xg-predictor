from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
ML_DIR = ROOT_DIR / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, baseline_xg, features_from_shot_payload  # noqa: E402

try:
    from catboost import CatBoostClassifier, Pool
except Exception:  # pragma: no cover - API should still demo without CatBoost installed.
    CatBoostClassifier = None  # type: ignore[assignment]
    Pool = None  # type: ignore[assignment]

try:
    import joblib
except Exception:  # pragma: no cover - API should still demo without LightGBM installed.
    joblib = None  # type: ignore[assignment]


ARTIFACT_DIR = ML_DIR / "artifacts"
CATBOOST_MODEL_PATH = ARTIFACT_DIR / "catboost_xg.cbm"
CATBOOST_SCHEMA_PATH = ARTIFACT_DIR / "feature_schema.json"
LIGHTGBM_MODEL_PATH = ARTIFACT_DIR / "lightgbm_xg.pkl"
LIGHTGBM_SCHEMA_PATH = ARTIFACT_DIR / "lightgbm_feature_schema.json"
DEFAULT_EVENTS_DIR = Path(os.environ.get("STATSBOMB_EVENTS_DIR", "/Users/mateichiriac/Downloads/league_phase/data"))
DEFAULT_STAGE = os.environ.get("STATSBOMB_STAGE_LABEL", "League phase")

app = FastAPI(title="xG Shot Lab API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ShotPayload(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    x: float | None = None
    y: float | None = None
    location: list[float] | None = None
    body_part: str | dict[str, Any] | None = Field(default=None, alias="bodyPart")
    technique: str | dict[str, Any] | None = None
    play_pattern: str | dict[str, Any] | None = Field(default=None, alias="playPattern")
    under_pressure: bool | int | None = Field(default=None, alias="underPressure")
    one_on_one: bool | int | None = Field(default=None, alias="oneOnOne")
    first_time: bool | int | None = Field(default=None, alias="firstTime")
    keeper_x: float | None = Field(default=None, alias="keeperX")
    keeper_y: float | None = Field(default=None, alias="keeperY")
    defenders_in_cone: float | None = Field(default=None, alias="defendersInCone")
    model: str | None = None


def _load_schema(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"feature_columns": FEATURE_COLUMNS}
    return json.loads(path.read_text(encoding="utf-8"))


def _frame_from_features(features: dict[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{column: features.get(column) for column in feature_columns}])


def _lightgbm_frame(features: dict[str, Any], schema: dict[str, Any]) -> pd.DataFrame:
    feature_columns = schema.get("feature_columns", FEATURE_COLUMNS)
    frame = _frame_from_features(features, feature_columns)
    for column in schema.get("numeric_features", NUMERIC_FEATURES):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    categories = schema.get("categorical_values", {})
    for column in schema.get("categorical_features", CATEGORICAL_FEATURES):
        if column in frame:
            frame[column] = pd.Categorical(
                frame[column].fillna("unknown").astype(str),
                categories=categories.get(column),
            )
    return frame


def _sigmoid(raw_score: float) -> float:
    return 1.0 / (1.0 + math.exp(-raw_score))


def _feature_value(features: dict[str, Any], column: str) -> Any:
    value = features.get(column)
    if isinstance(value, float):
        return round(value, 4)
    return value


def _format_explanation(model: str, base_value: float, raw_score: float, features: dict[str, Any], values: list[float]) -> dict[str, Any]:
    contributions = [
        {
            "feature": column,
            "value": _feature_value(features, column),
            "contribution": round(float(value), 6),
            "direction": "up" if value >= 0 else "down",
        }
        for column, value in zip(FEATURE_COLUMNS, values)
    ]
    return {
        "model": model,
        "scale": "log_odds",
        "base_value": round(float(base_value), 6),
        "raw_score": round(float(raw_score), 6),
        "probability": round(max(0.0, min(1.0, _sigmoid(raw_score))), 4),
        "contributions": contributions,
    }


def _baseline_explanation(features: dict[str, Any]) -> dict[str, Any]:
    distance = float(features.get("distance", 24.0))
    angle = float(features.get("angle", 0.2))
    under_pressure = float(features.get("under_pressure", 0))
    one_on_one = float(features.get("one_on_one", 0))
    first_time = float(features.get("first_time", 0))
    defenders_in_cone = float(features.get("defenders_in_cone", 0))
    keeper_distance = float(features.get("keeper_distance_to_goal_center", 0))
    body_part = str(features.get("body_part", "unknown")).lower()

    body_part_effect = 0.0
    if "head" in body_part:
        body_part_effect = -0.55
    elif "foot" in body_part:
        body_part_effect = 0.08

    by_feature = {
        "x": 0.0,
        "y": 0.0,
        "distance": -0.095 * distance,
        "angle": 2.7 * angle,
        "keeper_x": 0.0,
        "keeper_y": 0.0,
        "keeper_distance_to_goal_center": 0.04 * keeper_distance,
        "defenders_in_cone": -0.08 * defenders_in_cone,
        "under_pressure": -0.45 * under_pressure,
        "one_on_one": 0.75 * one_on_one,
        "first_time": -0.2 * first_time,
        "body_part": body_part_effect,
        "technique": 0.0,
        "play_pattern": 0.0,
    }
    base_value = -1.35
    values = [by_feature[column] for column in FEATURE_COLUMNS]
    return _format_explanation("baseline", base_value, base_value + sum(values), features, values)


def _name(value: Any, default: str = "unknown") -> str:
    if isinstance(value, dict):
        raw = value.get("name") or value.get("id")
    else:
        raw = value
    return default if raw in (None, "") else str(raw)


def _is_goal_event(event: dict[str, Any]) -> bool:
    return _name(event.get("type"), "").lower() == "shot" and _name((event.get("shot") or {}).get("outcome"), "").lower() == "goal"


def _event_location(event: dict[str, Any]) -> tuple[float, float] | None:
    location = event.get("location")
    if isinstance(location, list) and len(location) >= 2:
        return float(location[0]), float(location[1])
    return None


def _goal_id(match_file: str, event: dict[str, Any]) -> str:
    return f"{Path(match_file).stem}-{event.get('id')}"


def _event_files(events_dir: Path) -> list[Path]:
    if not events_dir.exists():
        return []
    return sorted(path for path in events_dir.glob("*.json") if path.is_file() and not path.name.endswith("_lineups.json"))


def _load_events(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return []
    return [event for event in payload if isinstance(event, dict)]


def _match_name(events: list[dict[str, Any]]) -> str:
    teams: list[str] = []
    for event in events:
        team = _name(event.get("team"), "")
        if team and team not in teams:
            teams.append(team)
        if len(teams) == 2:
            break
    return " vs ".join(teams) if teams else "Unknown match"


def _goal_summary(
    match_file: str,
    event: dict[str, Any],
    frame_count: int,
    match_name: str,
    goal_number: int,
    match_goal_count: int,
) -> dict[str, Any]:
    shot = event.get("shot") or {}
    location = event.get("location") or [None, None]
    return {
        "id": _goal_id(match_file, event),
        "match_file": match_file,
        "match": match_name,
        "stage": DEFAULT_STAGE,
        "goal_number": goal_number,
        "match_goal_count": match_goal_count,
        "minute": event.get("minute"),
        "second": event.get("second"),
        "team": _name(event.get("team")),
        "player": _name(event.get("player")),
        "title": f"{_name(event.get('player'))} · {_name(event.get('team'))}",
        "location": location[:2],
        "statsbomb_xg": shot.get("statsbomb_xg"),
        "body_part": _name(shot.get("body_part")),
        "technique": _name(shot.get("technique")),
        "play_pattern": _name(event.get("play_pattern")),
        "frame_count": frame_count,
    }


def _freeze_positions(goal_event: dict[str, Any]) -> list[dict[str, Any]]:
    positions: list[dict[str, Any]] = []
    for index, player in enumerate((goal_event.get("shot") or {}).get("freeze_frame") or []):
        if not isinstance(player, dict):
            continue
        location = player.get("location")
        if not isinstance(location, list) or len(location) < 2:
            continue
        position = _name(player.get("position"), "").lower()
        if "goalkeeper" in position and not player.get("teammate"):
            kind = "keeper"
            label = "GK"
        elif player.get("teammate"):
            kind = "attacker"
            label = f"A{index + 1}"
        else:
            kind = "defender"
            label = f"D{index + 1}"
        positions.append(
            {
                "id": f"ff-{index}",
                "type": kind,
                "label": label,
                "x": float(location[0]),
                "y": float(location[1]),
                "player": _name(player.get("player")),
            }
        )
    return positions


def _clamp_pitch(value: float, upper: float) -> float:
    return round(max(0.0, min(upper, value)), 2)


def _moving_positions_for_frame(
    event: dict[str, Any],
    goal_event: dict[str, Any],
    freeze_positions: list[dict[str, Any]],
    step: int,
    total_steps: int,
) -> list[dict[str, Any]]:
    current_location = _event_location(event) or _event_location(goal_event)
    final_location = _event_location(goal_event) or current_location
    if current_location is None or final_location is None:
        return freeze_positions

    progress = 1.0 if total_steps <= 1 else max(0.0, min(1.0, step / (total_steps - 1)))
    remaining = 1.0 - progress
    dx = current_location[0] - final_location[0]
    dy = current_location[1] - final_location[1]
    event_player = _name(event.get("player"), "")
    goal_team = _name(goal_event.get("team"))
    event_team = _name(event.get("team"))
    player_found = False
    positions: list[dict[str, Any]] = []

    for index, player in enumerate(freeze_positions):
        kind = player.get("type")
        weight = {"keeper": 0.08, "defender": 0.34, "attacker": 0.46}.get(kind, 0.35)
        stagger_x = ((index % 5) - 2) * 0.22 * remaining
        stagger_y = ((index % 3) - 1) * 0.18 * remaining
        x = float(player["x"]) + (dx * weight * remaining) + stagger_x
        y = float(player["y"]) + (dy * weight * remaining) + stagger_y

        if kind == "keeper":
            x = float(player["x"]) + (dx * 0.035 * remaining)
            y = float(player["y"]) + (dy * 0.10 * remaining)

        if event_player and event_team == goal_team and player.get("player") == event_player:
            player_found = True
            x = (current_location[0] * 0.86) + (float(player["x"]) * 0.14)
            y = (current_location[1] * 0.86) + (float(player["y"]) * 0.14)

        positions.append(
            {
                **player,
                "x": _clamp_pitch(x, 120.0),
                "y": _clamp_pitch(y, 80.0),
            }
        )

    if event_player and event_team == goal_team and not player_found:
        label = "S" if event is goal_event else "A"
        positions.append(
            {
                "id": "phase-actor",
                "type": "attacker",
                "label": label,
                "x": _clamp_pitch(current_location[0], 120.0),
                "y": _clamp_pitch(current_location[1], 80.0),
                "player": event_player,
                "synthetic": True,
            }
        )

    return positions


def _phase_events(events: list[dict[str, Any]], goal_index: int) -> list[dict[str, Any]]:
    goal = events[goal_index]
    possession = goal.get("possession")
    period = goal.get("period")
    goal_team = _name(goal.get("team"))
    start = goal_index
    while start > 0:
        previous = events[start - 1]
        if previous.get("possession") != possession or previous.get("period") != period:
            break
        start -= 1

    located = [
        event
        for event in events[start : goal_index + 1]
        if (_event_location(event) is not None or event is goal) and (event is goal or _name(event.get("team")) == goal_team)
    ]
    return located[-18:]


def _goal_payload_at_event(event: dict[str, Any], goal_event: dict[str, Any], positions: list[dict[str, Any]]) -> dict[str, Any] | None:
    location = _event_location(event) or _event_location(goal_event)
    if location is None:
        return None
    shot = goal_event.get("shot") or {}
    return {
        "x": location[0],
        "y": location[1],
        "body_part": _name(shot.get("body_part")),
        "technique": _name(shot.get("technique")),
        "play_pattern": _name(goal_event.get("play_pattern")),
        "under_pressure": bool(goal_event.get("under_pressure")),
        "one_on_one": bool(shot.get("one_on_one", False)),
        "first_time": bool(shot.get("first_time", False)),
        "positions": positions,
    }


class Predictor:
    def __init__(self) -> None:
        self.catboost_model: Any | None = None
        self.catboost_schema: dict[str, Any] = {"feature_columns": FEATURE_COLUMNS}
        self.lightgbm_model: Any | None = None
        self.lightgbm_schema: dict[str, Any] = {"feature_columns": FEATURE_COLUMNS}
        self._load()

    def _load(self) -> None:
        if CATBOOST_MODEL_PATH.exists() and CatBoostClassifier is not None:
            self.catboost_model = CatBoostClassifier()
            self.catboost_model.load_model(str(CATBOOST_MODEL_PATH))
            self.catboost_schema = _load_schema(CATBOOST_SCHEMA_PATH)

        if LIGHTGBM_MODEL_PATH.exists() and joblib is not None:
            try:
                self.lightgbm_model = joblib.load(LIGHTGBM_MODEL_PATH)
                self.lightgbm_schema = _load_schema(LIGHTGBM_SCHEMA_PATH)
            except Exception:
                self.lightgbm_model = None

    @property
    def status(self) -> str:
        if self.catboost_model is not None and self.lightgbm_model is not None:
            return "catboost+lightgbm"
        if self.catboost_model is not None:
            return "catboost"
        if self.lightgbm_model is not None:
            return "lightgbm"
        return "baseline"

    def _predict_catboost(self, features: dict[str, Any]) -> float | None:
        if self.catboost_model is None:
            return None
        feature_columns = self.catboost_schema.get("feature_columns", FEATURE_COLUMNS)
        frame = _frame_from_features(features, feature_columns)
        return round(float(self.catboost_model.predict_proba(frame)[0][1]), 4)

    def _predict_lightgbm(self, features: dict[str, Any]) -> float | None:
        if self.lightgbm_model is None:
            return None
        frame = _lightgbm_frame(features, self.lightgbm_schema)
        return round(float(self.lightgbm_model.predict_proba(frame)[0][1]), 4)

    def _explain_catboost(self, features: dict[str, Any]) -> dict[str, Any] | None:
        if self.catboost_model is None or Pool is None:
            return None
        feature_columns = self.catboost_schema.get("feature_columns", FEATURE_COLUMNS)
        frame = _frame_from_features(features, feature_columns)
        cat_indices = self.catboost_schema.get(
            "cat_feature_indices",
            [feature_columns.index(column) for column in CATEGORICAL_FEATURES if column in feature_columns],
        )
        pool = Pool(frame, cat_features=cat_indices)
        shap_row = self.catboost_model.get_feature_importance(pool, type="ShapValues")[0]
        contribution_by_feature = dict(zip(feature_columns, [float(value) for value in shap_row[:-1]]))
        values = [contribution_by_feature.get(column, 0.0) for column in FEATURE_COLUMNS]
        base_value = float(shap_row[-1])
        return _format_explanation("catboost", base_value, base_value + sum(values), features, values)

    def _explain_lightgbm(self, features: dict[str, Any]) -> dict[str, Any] | None:
        if self.lightgbm_model is None:
            return None
        frame = _lightgbm_frame(features, self.lightgbm_schema)
        booster = getattr(self.lightgbm_model, "booster_", self.lightgbm_model)
        shap_row = booster.predict(frame, pred_contrib=True)[0]
        feature_columns = self.lightgbm_schema.get("feature_columns", FEATURE_COLUMNS)
        contribution_by_feature = dict(zip(feature_columns, [float(value) for value in shap_row[:-1]]))
        values = [contribution_by_feature.get(column, 0.0) for column in FEATURE_COLUMNS]
        base_value = float(shap_row[-1])
        return _format_explanation("lightgbm", base_value, base_value + sum(values), features, values)

    def explain(self, features: dict[str, Any]) -> dict[str, dict[str, Any]]:
        explanations = {"baseline": _baseline_explanation(features)}
        catboost = self._explain_catboost(features)
        if catboost is not None:
            explanations["catboost"] = catboost
        lightgbm = self._explain_lightgbm(features)
        if lightgbm is not None:
            explanations["lightgbm"] = lightgbm
        return explanations

    def predict(
        self,
        payload: dict[str, Any],
        include_explanations: bool = True,
    ) -> tuple[float, dict[str, Any], str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        features = features_from_shot_payload(payload)
        predictions: dict[str, dict[str, Any]] = {
            "baseline": {"xg": baseline_xg(features), "model_status": "baseline"},
        }
        explanations = self.explain(features) if include_explanations else {}

        catboost_xg = self._predict_catboost(features)
        if catboost_xg is not None:
            predictions["catboost"] = {"xg": max(0.0, min(1.0, catboost_xg)), "model_status": "catboost"}

        lightgbm_xg = self._predict_lightgbm(features)
        if lightgbm_xg is not None:
            predictions["lightgbm"] = {"xg": max(0.0, min(1.0, lightgbm_xg)), "model_status": "lightgbm"}

        requested_model = str(payload.get("model") or "").strip().lower()
        if requested_model == "lgbm":
            requested_model = "lightgbm"
        if requested_model in predictions:
            selected = requested_model
        elif "catboost" in predictions:
            selected = "catboost"
        elif "lightgbm" in predictions:
            selected = "lightgbm"
        else:
            selected = "baseline"

        selected_prediction = predictions[selected]
        return selected_prediction["xg"], features, selected_prediction["model_status"], predictions, explanations


predictor = Predictor()


class GoalStore:
    def __init__(self, events_dir: Path) -> None:
        self.events_dir = events_dir
        self._summaries: list[dict[str, Any]] | None = None
        self._lookup: dict[str, tuple[Path, int, dict[str, Any]]] = {}

    def summaries(self) -> list[dict[str, Any]]:
        if self._summaries is not None:
            return self._summaries

        summaries: list[dict[str, Any]] = []
        lookup: dict[str, tuple[Path, int, dict[str, Any]]] = {}
        for path in _event_files(self.events_dir):
            events = _load_events(path)
            match_name = _match_name(events)
            goal_indices = [index for index, event in enumerate(events) if _is_goal_event(event)]
            match_goal_count = len(goal_indices)
            for goal_number, index in enumerate(goal_indices, start=1):
                event = events[index]
                frames = _phase_events(events, index)
                summary = _goal_summary(path.name, event, len(frames), match_name, goal_number, match_goal_count)
                summaries.append(summary)
                lookup[summary["id"]] = (path, index, summary)

        summaries.sort(key=lambda item: (item["match_file"], item["minute"] or 0, item["second"] or 0))
        self._summaries = summaries
        self._lookup = lookup
        return summaries

    def detail(self, goal_id: str) -> dict[str, Any] | None:
        self.summaries()
        target = self._lookup.get(goal_id)
        if target is None:
            return None

        path, goal_index, summary = target
        events = _load_events(path)
        goal_event = events[goal_index]
        freeze_positions = _freeze_positions(goal_event)
        phase = _phase_events(events, goal_index)
        frames: list[dict[str, Any]] = []

        for step, event in enumerate(phase):
            positions = _moving_positions_for_frame(event, goal_event, freeze_positions, step, len(phase))
            payload = _goal_payload_at_event(event, goal_event, positions)
            if payload is None:
                continue
            xg, features, model_status, predictions, _ = predictor.predict(payload, include_explanations=False)
            location = _event_location(event) or _event_location(goal_event) or (None, None)
            frames.append(
                {
                    "step": step,
                    "event_id": event.get("id"),
                    "index": event.get("index"),
                    "minute": event.get("minute"),
                    "second": event.get("second"),
                    "type": _name(event.get("type")),
                    "team": _name(event.get("team")),
                    "player": _name(event.get("player")),
                    "x": location[0],
                    "y": location[1],
                    "is_goal": event is goal_event,
                    "players": positions,
                    "payload": payload,
                    "features_used": features,
                    "model_status": model_status,
                    "xg": xg,
                    "predictions": predictions,
                }
            )

        return {
            "goal": {**summary, "frame_count": len(frames)},
            "frames": frames,
            "freeze_positions": freeze_positions,
            "data_dir": str(self.events_dir),
        }


goal_store = GoalStore(DEFAULT_EVENTS_DIR)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_status": predictor.status,
        "available_models": {
            "catboost": predictor.catboost_model is not None,
            "lightgbm": predictor.lightgbm_model is not None,
        },
    }


@app.get("/api/goals")
def goals() -> dict[str, Any]:
    summaries = goal_store.summaries()
    return {
        "data_dir": str(goal_store.events_dir),
        "goal_count": len(summaries),
        "goals": summaries,
    }


@app.get("/api/goals/{goal_id}")
def goal_detail(goal_id: str) -> dict[str, Any]:
    detail = goal_store.detail(goal_id)
    if detail is None:
        return {"error": "goal_not_found", "goal_id": goal_id, "frames": []}
    return detail


@app.post("/api/predict")
def predict(payload: ShotPayload) -> dict[str, Any]:
    raw = payload.model_dump(by_alias=False, exclude_none=True)
    raw.update(payload.model_extra or {})
    xg, features, model_status, predictions, explanations = predictor.predict(raw)
    return {
        "xg": xg,
        "model_status": model_status,
        "features_used": features,
        "predictions": predictions,
        "explanations": explanations,
    }
