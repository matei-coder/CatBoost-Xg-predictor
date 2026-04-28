from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from train_catboost import build_training_frame, metric_summary


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def categorical_values(frame: pd.DataFrame) -> dict[str, list[str]]:
    return {
        column: sorted(frame[column].fillna("unknown").astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }


def prepare_lightgbm_frame(frame: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    prepared = frame.copy()
    for column in NUMERIC_FEATURES:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce").fillna(0.0)
    for column in CATEGORICAL_FEATURES:
        prepared[column] = pd.Categorical(
            prepared[column].fillna("unknown").astype(str),
            categories=categories[column],
        )
    return prepared


def train(
    events_dir: Path,
    artifact_dir: Path,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    num_leaves: int,
    test_size: float,
) -> dict[str, Any]:
    import joblib
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import train_test_split

    frame = build_training_frame(events_dir)
    if frame["goal"].nunique() < 2:
        raise RuntimeError("Training data must include at least one goal and one non-goal shot")

    categories = categorical_values(frame)
    prepared = prepare_lightgbm_frame(frame, categories)
    stratify = prepared["goal"] if prepared["goal"].value_counts().min() >= 2 else None
    train_frame, valid_frame = train_test_split(
        prepared,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    model = LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        class_weight="balanced",
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        train_frame[FEATURE_COLUMNS],
        train_frame["goal"],
        eval_set=[(valid_frame[FEATURE_COLUMNS], valid_frame["goal"])],
        eval_metric="binary_logloss",
        categorical_feature=CATEGORICAL_FEATURES,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "lightgbm_xg.pkl"
    schema_path = artifact_dir / "lightgbm_feature_schema.json"
    metrics_path = artifact_dir / "lightgbm_metrics.json"

    joblib.dump(model, model_path)
    schema = {
        "model_type": "lightgbm",
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_values": categories,
        "target": "goal",
        "coordinate_system": "StatsBomb 120x80, attacking goal at x=120",
    }
    metrics = {
        "shots": int(len(prepared)),
        "goals": int(prepared["goal"].sum()),
        "goal_rate": float(prepared["goal"].mean()),
        "train": metric_summary(model, train_frame),
        "validation": metric_summary(model, valid_frame),
    }

    schema_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return {"model_path": str(model_path), "schema_path": str(schema_path), "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LightGBM xG model from StatsBomb open-data events JSON.")
    parser.add_argument("--events-dir", required=True, type=Path, help="Directory containing StatsBomb event JSON files.")
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR, type=Path, help="Where model artifacts are written.")
    parser.add_argument("--n-estimators", default=700, type=int)
    parser.add_argument("--max-depth", default=-1, type=int)
    parser.add_argument("--num-leaves", default=31, type=int)
    parser.add_argument("--learning-rate", default=0.04, type=float)
    parser.add_argument("--test-size", default=0.2, type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train(
        events_dir=args.events_dir,
        artifact_dir=args.artifact_dir,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        test_size=args.test_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
