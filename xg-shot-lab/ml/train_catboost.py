from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, features_from_shot_payload, goal_target_from_event, is_shot_event


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def iter_event_files(events_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in events_dir.rglob("*.json")
        if path.is_file() and not path.name.endswith("_lineups.json")
    )


def load_json_events(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [event for event in payload if isinstance(event, dict)]
    raise ValueError(f"{path} does not contain a StatsBomb-style event list")


def build_training_frame(events_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in iter_event_files(events_dir):
        for event in load_json_events(path):
            if not is_shot_event(event):
                continue
            row = features_from_shot_payload(event)
            row["goal"] = goal_target_from_event(event)
            row["match_file"] = path.name
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No shot events found under {events_dir}")
    return pd.DataFrame(rows)


def metric_summary(model: Any, frame: pd.DataFrame) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    x = frame[FEATURE_COLUMNS]
    y = frame["goal"]
    proba = model.predict_proba(x)[:, 1]
    summary = {"log_loss": float(log_loss(y, proba, labels=[0, 1]))}
    if y.nunique() > 1:
        summary["roc_auc"] = float(roc_auc_score(y, proba))
        summary["average_precision"] = float(average_precision_score(y, proba))
    return summary


def train(events_dir: Path, artifact_dir: Path, iterations: int, depth: int, learning_rate: float, test_size: float) -> dict[str, Any]:
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import train_test_split

    frame = build_training_frame(events_dir)
    if frame["goal"].nunique() < 2:
        raise RuntimeError("Training data must include at least one goal and one non-goal shot")

    stratify = frame["goal"] if frame["goal"].value_counts().min() >= 2 else None
    train_frame, valid_frame = train_test_split(
        frame,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    cat_indices = [FEATURE_COLUMNS.index(column) for column in CATEGORICAL_FEATURES]
    train_pool = Pool(train_frame[FEATURE_COLUMNS], label=train_frame["goal"], cat_features=cat_indices)
    valid_pool = Pool(valid_frame[FEATURE_COLUMNS], label=valid_frame["goal"], cat_features=cat_indices)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        random_seed=42,
        auto_class_weights="Balanced",
        verbose=100,
    )
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "catboost_xg.cbm"
    schema_path = artifact_dir / "feature_schema.json"
    metrics_path = artifact_dir / "metrics.json"
    sample_path = artifact_dir / "training_sample.csv"

    model.save_model(str(model_path))
    schema = {
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "cat_feature_indices": cat_indices,
        "target": "goal",
        "coordinate_system": "StatsBomb 120x80, attacking goal at x=120",
    }
    metrics = {
        "shots": int(len(frame)),
        "goals": int(frame["goal"].sum()),
        "goal_rate": float(frame["goal"].mean()),
        "train": metric_summary(model, train_frame),
        "validation": metric_summary(model, valid_frame),
    }

    schema_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    frame.head(500).to_csv(sample_path, index=False)
    return {"model_path": str(model_path), "schema_path": str(schema_path), "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CatBoost xG model from StatsBomb open-data events JSON.")
    parser.add_argument("--events-dir", required=True, type=Path, help="Directory containing StatsBomb event JSON files.")
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR, type=Path, help="Where model artifacts are written.")
    parser.add_argument("--iterations", default=800, type=int)
    parser.add_argument("--depth", default=6, type=int)
    parser.add_argument("--learning-rate", default=0.04, type=float)
    parser.add_argument("--test-size", default=0.2, type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train(
        events_dir=args.events_dir,
        artifact_dir=args.artifact_dir,
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        test_size=args.test_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
