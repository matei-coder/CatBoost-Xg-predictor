# xG Shot Lab API

FastAPI service for the pitch visualizer. It exposes `POST /api/predict` and returns:

```json
{
  "xg": 0.1234,
  "model_status": "catboost",
  "features_used": {
    "x": 102.0,
    "y": 39.0,
    "distance": 18.03,
    "angle": 0.43
  },
  "predictions": {
    "baseline": {
      "xg": 0.0901,
      "model_status": "baseline"
    },
    "catboost": {
      "xg": 0.1234,
      "model_status": "catboost"
    },
    "lightgbm": {
      "xg": 0.1188,
      "model_status": "lightgbm"
    }
  }
}
```

If trained artifacts are missing, the API uses a deterministic baseline heuristic and returns `"model_status": "baseline"` so the frontend can still demo. If both CatBoost and LightGBM artifacts exist, `xg` defaults to CatBoost for backward compatibility and `predictions` contains both model outputs.

## Run

From `xg-shot-lab`:

```bash
uvicorn api.main:app --reload --port 8000
```

Use `"model": "lightgbm"` or `"model": "catboost"` in the request body to choose which model populates the top-level `xg`.

Example request:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"x": 104, "y": 40, "model": "lightgbm", "bodyPart": "Right Foot", "technique": "Normal", "playPattern": "Open Play", "underPressure": false}'
```
