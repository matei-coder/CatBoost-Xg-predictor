# xG Model Training

This folder contains the StatsBomb event ingestion plus CatBoost and LightGBM training pipelines. Both models use the same shot extraction, target, engineered features, random seed, and validation split pattern so their metrics are comparable.

## Data

Download StatsBomb open data and point the trainer at a directory containing match event JSON files. The trainer reads recursively and skips `*_lineups.json`, so both the standard open-data layout and the provided flat folder work.

```text
statsbomb-open-data/
  data/
    events/
      22912.json
      22913.json
      ...
```

Provided local dataset path:

```text
/Users/mateichiriac/Downloads/league_phase/data
```

That folder is flat, with files like `4028979.json` alongside `4028979_lineups.json`.

The trainer recursively reads `*.json`, keeps `Shot` events, builds a goal/non-goal target from `shot.outcome.name`, and engineers:

- `x`, `y`
- distance and angle to goal
- goalkeeper coordinates and distance to goal center
- a simple defender count in the shot-to-goal channel from `shot.freeze_frame`
- body part, technique, play pattern
- under pressure, one-on-one, first-time indicators

## Train

From `xg-shot-lab`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 ml/train_catboost.py --events-dir /path/to/statsbomb-open-data/data/events
python3 ml/train_lightgbm.py --events-dir /path/to/statsbomb-open-data/data/events
```

With the provided dataset:

```bash
python3 ml/train_catboost.py --events-dir /Users/mateichiriac/Downloads/league_phase/data
python3 ml/train_lightgbm.py --events-dir /Users/mateichiriac/Downloads/league_phase/data
```

CatBoost artifacts are written to `ml/artifacts/`:

- `catboost_xg.cbm`
- `feature_schema.json`
- `metrics.json`
- `training_sample.csv`

LightGBM artifacts are written to `ml/artifacts/`:

- `lightgbm_xg.pkl`
- `lightgbm_feature_schema.json`
- `lightgbm_metrics.json`

Once model files exist, restarting the API makes `POST /api/predict` return top-level `xg` plus a `predictions` object with `baseline`, `catboost`, and `lightgbm` entries when available.
