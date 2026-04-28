import { Braces, Loader2, TrendingUp } from "lucide-react";

const MODEL_OPTIONS = [
  { id: "catboost", label: "CatBoost" },
  { id: "lightgbm", label: "LightGBM" },
  { id: "baseline", label: "Baseline" },
];

const FEATURE_LABELS = {
  x: "Shot x",
  y: "Shot y",
  distance: "Distance",
  angle: "Angle",
  keeper_x: "Keeper x",
  keeper_y: "Keeper y",
  keeper_distance_to_goal_center: "Keeper distance",
  defenders_in_cone: "Defensive pressure",
  under_pressure: "Under pressure",
  one_on_one: "1v1",
  first_time: "First time",
  body_part: "Body part",
  technique: "Technique",
  play_pattern: "Play pattern",
};

function formatProbability(value) {
  if (value === null || value === undefined) return "—";
  return `${Math.round(value * 1000) / 10}%`;
}

function formatContribution(value) {
  if (!Number.isFinite(value)) return "0.000";
  const rounded = Math.round(value * 1000) / 1000;
  return `${rounded >= 0 ? "+" : ""}${rounded.toFixed(3)}`;
}

function formatFeatureValue(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2);
  return String(value);
}

function modelAvailable(model, availableModels) {
  if (model === "baseline") return true;
  return Boolean(availableModels?.[model]);
}

export default function PredictionCard({
  prediction,
  response,
  status,
  error,
  payload,
  selectedModel,
  availableModels,
  onModelChange,
}) {
  const predictions = response?.predictions ?? {};
  const displayedPrediction = predictions[selectedModel]?.xg ?? prediction;
  const pct = displayedPrediction === null || displayedPrediction === undefined ? 0 : Math.round(displayedPrediction * 100);
  const selectedLabel = MODEL_OPTIONS.find((model) => model.id === selectedModel)?.label ?? "CatBoost";
  const explanation = response?.explanations?.[selectedModel];
  const contributions = [...(explanation?.contributions ?? [])].sort(
    (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution),
  );
  const maxContribution = Math.max(0.001, ...contributions.map((item) => Math.abs(item.contribution)));

  return (
    <section className="prediction-card">
      <div className="panel-heading tight">
        <div>
          <p className="section-kicker">Model endpoint</p>
          <h2>Predicted xG</h2>
        </div>
        {status === "loading" ? <Loader2 className="spin" size={18} aria-hidden="true" /> : <TrendingUp size={18} aria-hidden="true" />}
      </div>

      <div className="model-toggle" aria-label="Prediction model">
        {MODEL_OPTIONS.map((model) => (
          <button
            className={selectedModel === model.id ? "model-option active" : "model-option"}
            disabled={!modelAvailable(model.id, availableModels)}
            key={model.id}
            type="button"
            onClick={() => onModelChange(model.id)}
          >
            {model.label}
          </button>
        ))}
      </div>

      <div className="xg-readout" aria-live="polite">
        <strong>{formatProbability(displayedPrediction)}</strong>
        <span>{selectedLabel}</span>
        <div className="xg-bar" aria-hidden="true">
          <span style={{ width: `${pct}%` }} />
        </div>
      </div>

      {error ? <p className="error-text">{error}</p> : <p className="hint-text">Ready for the model endpoint.</p>}

      {Object.keys(predictions).length ? (
        <div className="model-comparison" aria-label="Model comparison">
          {MODEL_OPTIONS.filter((model) => predictions[model.id]).map((model) => (
            <div className={selectedModel === model.id ? "comparison-row active" : "comparison-row"} key={model.id}>
              <span>{model.label}</span>
              <strong>{formatProbability(predictions[model.id]?.xg)}</strong>
            </div>
          ))}
        </div>
      ) : null}

      {explanation ? (
        <section className="shap-panel" aria-label="SHAP explanation">
          <div className="shap-heading">
            <div>
              <p className="section-kicker">{selectedModel === "baseline" ? "Formula breakdown" : "SHAP breakdown"}</p>
              <h2>Feature impact</h2>
            </div>
            <span>{explanation.scale}</span>
          </div>

          <div className="shap-summary">
            <div>
              <span>Base</span>
              <strong>{formatContribution(explanation.base_value)}</strong>
            </div>
            <div>
              <span>Score</span>
              <strong>{formatContribution(explanation.raw_score)}</strong>
            </div>
            <div>
              <span>xG</span>
              <strong>{formatProbability(explanation.probability)}</strong>
            </div>
          </div>

          <div className="shap-list">
            {contributions.map((item) => (
              <div className="shap-row" key={item.feature}>
                <div className="shap-label">
                  <strong>{FEATURE_LABELS[item.feature] ?? item.feature}</strong>
                  <span>{formatFeatureValue(item.value)}</span>
                </div>
                <div className="shap-track" aria-hidden="true">
                  <span
                    className={item.contribution >= 0 ? "positive" : "negative"}
                    style={{ width: `${Math.max(3, (Math.abs(item.contribution) / maxContribution) * 100)}%` }}
                  />
                </div>
                <strong className={item.contribution >= 0 ? "shap-value positive" : "shap-value negative"}>
                  {formatContribution(item.contribution)}
                </strong>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      <details className="payload-preview">
        <summary>
          <Braces size={16} aria-hidden="true" />
          Payload
        </summary>
        <pre>{JSON.stringify(payload, null, 2)}</pre>
      </details>
    </section>
  );
}
