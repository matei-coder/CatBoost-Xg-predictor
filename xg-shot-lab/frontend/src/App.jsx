import { useEffect, useMemo, useState } from "react";
import { Server } from "lucide-react";
import GoalsBrowser from "./components/GoalsBrowser.jsx";
import PositionBoard from "./components/PositionBoard.jsx";
import PredictionCard from "./components/PredictionCard.jsx";
import Sidebar from "./components/Sidebar.jsx";

const FIELD_LIMITS = {
  x: [0, 120],
  y: [0, 80],
};

const INITIAL_CONTEXT = {
  x: 102,
  y: 40,
  body_part: "Right Foot",
  technique: "Normal",
  play_pattern: "Regular Play",
  under_pressure: false,
  one_on_one: false,
  first_time: false,
  keeper_position: "Central",
};

const INITIAL_BOARD_ITEMS = [
  { id: "ball", type: "ball", label: "Ball", shortLabel: "", x: 104, y: 40 },
  { id: "keeper", type: "keeper", label: "Goalkeeper", shortLabel: "GK", x: 118.5, y: 40 },
  { id: "att-1", type: "attacker", label: "Shooter", shortLabel: "S", x: 102, y: 41.5 },
  { id: "att-2", type: "attacker", label: "Attacker 2", shortLabel: "A2", x: 109, y: 50 },
  { id: "def-1", type: "defender", label: "Defender 1", shortLabel: "D1", x: 111, y: 36 },
  { id: "def-2", type: "defender", label: "Defender 2", shortLabel: "D2", x: 113, y: 44 },
];

const API_CANDIDATES = [
  import.meta.env.VITE_API_BASE_URL,
  "",
  "http://127.0.0.1:8000",
].filter((value, index, values) => value !== undefined && values.indexOf(value) === index);

const PAGE_TITLES = {
  board: "Position board",
  goals: "Goals browser",
};

function clampNumber(value, [min, max]) {
  const number = Number(value);
  if (!Number.isFinite(number)) return min;
  return Math.min(max, Math.max(min, number));
}

function shotMetrics({ x, y }) {
  const goalX = 120;
  const goalY = 40;
  const goalWidth = 7.32;
  const distance = Math.hypot(goalX - x, goalY - y);
  const leftPost = Math.atan2(goalY - goalWidth / 2 - y, goalX - x);
  const rightPost = Math.atan2(goalY + goalWidth / 2 - y, goalX - x);
  const angle = Math.abs(rightPost - leftPost) * (180 / Math.PI);

  return {
    distance: Number(distance.toFixed(1)),
    angle: Number(Math.min(angle, 180).toFixed(1)),
  };
}

function parsePrediction(data) {
  const candidate = data?.xg_probability ?? data?.xg ?? data?.probability ?? data?.prediction ?? data?.score;
  const value = Number(candidate);
  return Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : null;
}

function distanceToShotLine(point, ball) {
  const goal = { x: 120, y: 40 };
  const abx = goal.x - ball.x;
  const aby = goal.y - ball.y;
  const denom = abx * abx + aby * aby;
  if (denom <= 0) return Math.hypot(point.x - ball.x, point.y - ball.y);
  const t = Math.max(0, Math.min(1, ((point.x - ball.x) * abx + (point.y - ball.y) * aby) / denom));
  const closest = { x: ball.x + t * abx, y: ball.y + t * aby };
  return Math.hypot(point.x - closest.x, point.y - closest.y);
}

function defensivePressure(items, ball) {
  const laneWidth = Math.max(5, Math.abs(ball.y - 40) * 0.45 + 4);
  const shotDepth = Math.max(120 - ball.x, 0.01);
  const pressure = items.reduce((total, item) => {
    if (item.type !== "defender" || item.x < ball.x || item.x > 120) return total;
    const laneFactor = Math.max(0, 1 - distanceToShotLine(item, ball) / laneWidth);
    if (laneFactor <= 0) return total;
    const depthProgress = Math.max(0, Math.min(1, (item.x - ball.x) / shotDepth));
    const depthFactor = 0.65 + 0.35 * (1 - depthProgress);
    return total + laneFactor * depthFactor;
  }, 0);
  return Number(pressure.toFixed(3));
}

async function apiRequest(path, options) {
  let lastError;
  for (const baseUrl of API_CANDIDATES) {
    try {
      const response = await fetch(`${baseUrl}${path}`, options);
      if (!response.ok) {
        throw new Error(`API ${response.status} at ${baseUrl || "relative proxy"}`);
      }
      return { data: await response.json(), baseUrl: baseUrl || "relative proxy" };
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError ?? new Error("Prediction API is unreachable.");
}

export default function App() {
  const [activePage, setActivePage] = useState("board");
  const [shotContext, setShotContext] = useState(INITIAL_CONTEXT);
  const [boardItems, setBoardItems] = useState(INITIAL_BOARD_ITEMS);
  const [selectedId, setSelectedId] = useState("ball");
  const [selectedModel, setSelectedModel] = useState("catboost");
  const [availableModels, setAvailableModels] = useState({ catboost: false, lightgbm: false });
  const [prediction, setPrediction] = useState(null);
  const [predictionResponse, setPredictionResponse] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const [modelStatus, setModelStatus] = useState("checking");
  const [apiBase, setApiBase] = useState("");

  const ball = boardItems.find((item) => item.id === "ball") ?? INITIAL_BOARD_ITEMS[0];
  const keeper = boardItems.find((item) => item.id === "keeper") ?? INITIAL_BOARD_ITEMS[1];
  const boardMetrics = useMemo(() => shotMetrics(ball), [ball]);
  const pressureScore = useMemo(() => defensivePressure(boardItems, ball), [ball, boardItems]);

  const boardPayload = useMemo(
    () => ({
      ...shotContext,
      model: selectedModel,
      x: ball.x,
      y: ball.y,
      keeperX: keeper.x,
      keeperY: keeper.y,
      defendersInCone: pressureScore,
      distance_to_goal: boardMetrics.distance,
      shot_angle: boardMetrics.angle,
      positions: boardItems.map(({ id, type, x, y }) => ({ id, type, x, y })),
    }),
    [ball, boardItems, boardMetrics, keeper, pressureScore, selectedModel, shotContext],
  );

  useEffect(() => {
    let cancelled = false;
    apiRequest("/api/health")
      .then(({ data, baseUrl }) => {
        if (cancelled) return;
        setModelStatus(data.model_status ?? "online");
        setAvailableModels(data.available_models ?? { catboost: false, lightgbm: false });
        if (data.available_models?.catboost) {
          setSelectedModel("catboost");
        } else if (data.available_models?.lightgbm) {
          setSelectedModel("lightgbm");
        } else {
          setSelectedModel("baseline");
        }
        setApiBase(baseUrl);
      })
      .catch(() => {
        if (cancelled) return;
        setModelStatus("offline");
        setAvailableModels({ catboost: false, lightgbm: false });
        setApiBase("");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function updateShotContext(next) {
    setShotContext((current) => {
      const changed = typeof next === "function" ? next(current) : next;
      return {
        ...current,
        ...changed,
        ...(Object.hasOwn(changed, "x") ? { x: clampNumber(changed.x, FIELD_LIMITS.x) } : {}),
        ...(Object.hasOwn(changed, "y") ? { y: clampNumber(changed.y, FIELD_LIMITS.y) } : {}),
      };
    });
    setError("");
  }

  function updateBoardContext(next) {
    const changed = typeof next === "function" ? next(shotContext) : next;
    updateShotContext(changed);
    if (Object.hasOwn(changed, "x") || Object.hasOwn(changed, "y")) {
      moveBoardItem("ball", {
        x: Object.hasOwn(changed, "x") ? changed.x : ball.x,
        y: Object.hasOwn(changed, "y") ? changed.y : ball.y,
      });
    }
  }

  function moveBoardItem(id, point) {
    setBoardItems((items) =>
      items.map((item) =>
        item.id === id
          ? {
              ...item,
              x: clampNumber(point.x, FIELD_LIMITS.x),
              y: clampNumber(point.y, FIELD_LIMITS.y),
            }
          : item,
      ),
    );
    setError("");
  }

  function addBoardItem(type) {
    const count = boardItems.filter((item) => item.type === type).length + 1;
    const prefix = type === "attacker" ? "A" : "D";
    const id = `${type}-${Date.now()}`;
    const item = {
      id,
      type,
      label: `${type === "attacker" ? "Attacker" : "Defender"} ${count}`,
      shortLabel: `${prefix}${count}`,
      x: type === "attacker" ? 98 : 110,
      y: type === "attacker" ? 32 + count * 6 : 30 + count * 7,
    };
    setBoardItems((items) => [...items, item]);
    setSelectedId(id);
  }

  function removeBoardItem(id) {
    setBoardItems((items) => items.filter((item) => item.id !== id));
    setSelectedId("ball");
  }

  function resetBoard() {
    setBoardItems(INITIAL_BOARD_ITEMS);
    setSelectedId("ball");
    setPrediction(null);
    setPredictionResponse(null);
    setStatus("idle");
    setError("");
  }

  async function predict(payload = boardPayload) {
    setStatus("loading");
    setError("");
    try {
      const { data, baseUrl } = await apiRequest("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const parsed = parsePrediction(data);
      if (parsed === null) throw new Error("Prediction response did not include a probability.");
      setPrediction(parsed);
      setPredictionResponse(data);
      setModelStatus(data.model_status ?? "online");
      setApiBase(baseUrl);
      setStatus("success");
    } catch (err) {
      setStatus("error");
      setModelStatus("offline");
      setPredictionResponse(null);
      setError(err.message || "Could not reach the prediction API.");
    }
  }

  return (
    <main className="app-shell">
      <Sidebar activePage={activePage} onNavigate={setActivePage} />
      <section className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">B2B xG decision workspace</p>
            <h1>{PAGE_TITLES[activePage] ?? "Shot Lab"}</h1>
          </div>
          <div className="topbar-actions" aria-label="Model status">
            <span className={`status-pill ${modelStatus === "offline" ? "offline" : modelStatus === "checking" ? "checking" : "online"}`}>
              <Server size={16} aria-hidden="true" />
              {modelStatus === "offline" ? "API offline" : `Model: ${modelStatus}`}
            </span>
            {apiBase ? <span className="api-chip">{apiBase}</span> : null}
          </div>
        </header>

        {activePage === "goals" ? (
          <GoalsBrowser apiRequest={apiRequest} onApiBaseChange={setApiBase} />
        ) : (
          <section className="page-grid">
            <PositionBoard
              items={boardItems}
              selectedId={selectedId}
              context={{ ...shotContext, x: ball.x, y: ball.y }}
              metrics={boardMetrics}
              defensivePressure={pressureScore}
              status={status}
              onSelect={setSelectedId}
              onMove={moveBoardItem}
              onAdd={addBoardItem}
              onRemove={removeBoardItem}
              onReset={resetBoard}
              onContextChange={updateBoardContext}
              onSubmit={() => predict(boardPayload)}
            />
            <PredictionCard
              prediction={prediction}
              response={predictionResponse}
              status={status}
              error={error}
              payload={boardPayload}
              modelStatus={modelStatus}
              selectedModel={selectedModel}
              availableModels={availableModels}
              onModelChange={setSelectedModel}
            />
          </section>
        )}
      </section>
    </main>
  );
}
