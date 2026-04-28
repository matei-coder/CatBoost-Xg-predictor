# xG Shot Lab

CatBoost and LightGBM xG model training plus a React pitch visualizer for StatsBomb shot data.

## Project Layout

```text
xg-shot-lab/
  api/        FastAPI prediction service
  frontend/   React/Vite shot visualizer
  ml/         StatsBomb ingestion, feature engineering, model training
```

## Data

The current local StatsBomb-style event data is here:

```text
/Users/mateichiriac/Downloads/league_phase/data
```

The trainer reads the flat match JSON files and skips `*_lineups.json`.

## Backend And Model

```bash
cd "/Users/mateichiriac/Documents/New project/xg-shot-lab"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 ml/train_catboost.py --events-dir /Users/mateichiriac/Downloads/league_phase/data
python3 ml/train_lightgbm.py --events-dir /Users/mateichiriac/Downloads/league_phase/data
uvicorn api.main:app --reload --port 8000
```

If trained model artifacts do not exist yet, the API still serves `POST /api/predict` with a deterministic baseline xG heuristic. When both artifacts are present, `/api/health` reports `catboost+lightgbm`, and `/api/predict` returns a `predictions` object with baseline, CatBoost, and LightGBM values.

## Frontend

```bash
cd "/Users/mateichiriac/Documents/New project/xg-shot-lab/frontend"
npm install
npm run dev
```

Vite proxies `/api` to `http://localhost:8000`, so the frontend can call the FastAPI service directly during development.

## Quick API Payload

```json
{
  "x": 104,
  "y": 40,
  "body_part": "Right Foot",
  "technique": "Normal",
  "play_pattern": "Regular Play",
  "under_pressure": false,
  "one_on_one": false,
  "first_time": false,
  "keeperX": 118.5,
  "keeperY": 40,
  "model": "lightgbm"
}
```
