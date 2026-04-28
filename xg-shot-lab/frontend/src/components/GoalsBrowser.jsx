import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Filter, Loader2, Pause, Play, RotateCcw, Search, Trophy } from "lucide-react";

const PITCH = { width: 120, height: 80 };
const MODEL_OPTIONS = [
  { id: "catboost", label: "CatBoost" },
  { id: "lightgbm", label: "LightGBM" },
  { id: "baseline", label: "Baseline" },
];

function formatProbability(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "--";
  return `${Math.round(numeric * 1000) / 10}%`;
}

function formatClock(item) {
  const minute = Number.isFinite(Number(item?.minute)) ? Number(item.minute) : 0;
  const second = Number.isFinite(Number(item?.second)) ? Number(item.second) : 0;
  return `${minute}:${String(second).padStart(2, "0")}`;
}

function goalNumberLabel(goal) {
  if (!goal?.goal_number) return "Gol --";
  return `Gol ${goal.goal_number}/${goal.match_goal_count ?? goal.goal_number}`;
}

function hasLocation(frame) {
  return Number.isFinite(Number(frame?.x)) && Number.isFinite(Number(frame?.y));
}

function safePercent(value, total) {
  if (!total) return 0;
  return Math.max(0, Math.min(100, (value / total) * 100));
}

function pitchStyle(point) {
  return {
    left: `${safePercent(Number(point.x), PITCH.width)}%`,
    top: `${safePercent(Number(point.y), PITCH.height)}%`,
  };
}

function estimatedScenePlayers(freezePositions, currentFrame, frames, frameIndex) {
  if (currentFrame?.players?.length) return currentFrame.players;
  if (!freezePositions.length || !hasLocation(currentFrame)) return freezePositions;

  const finalFrame = frames[frames.length - 1] ?? currentFrame;
  const progress = frames.length <= 1 ? 1 : frameIndex / (frames.length - 1);
  const remaining = 1 - progress;
  const dx = Number(currentFrame.x) - Number(finalFrame.x);
  const dy = Number(currentFrame.y) - Number(finalFrame.y);

  return freezePositions.map((player, index) => {
    const weight = player.type === "keeper" ? 0.08 : player.type === "attacker" ? 0.46 : 0.34;
    const x = Number(player.x) + dx * weight * remaining + ((index % 5) - 2) * 0.22 * remaining;
    const y = Number(player.y) + dy * weight * remaining + ((index % 3) - 1) * 0.18 * remaining;
    return {
      ...player,
      x: Math.max(0, Math.min(PITCH.width, x)),
      y: Math.max(0, Math.min(PITCH.height, y)),
    };
  });
}

function GoalPhasePitch({ frames, frameIndex, freezePositions }) {
  const path = frames.slice(0, frameIndex + 1).filter(hasLocation);
  const currentFrame = frames[frameIndex];
  const currentLocation = hasLocation(currentFrame) ? currentFrame : path[path.length - 1];
  const pathPoints = path.map((frame) => `${frame.x},${frame.y}`).join(" ");
  const scenePlayers = estimatedScenePlayers(freezePositions, currentFrame, frames, frameIndex);

  return (
    <div className="goal-pitch" aria-label="Goal phase pitch">
      <svg className="goal-pitch-svg" viewBox={`0 0 ${PITCH.width} ${PITCH.height}`} role="img" aria-hidden="true">
        <rect className="pitch-fill" x="0" y="0" width="120" height="80" />
        <rect className="pitch-line" x="2" y="2" width="116" height="76" />
        <line className="pitch-line" x1="60" y1="2" x2="60" y2="78" />
        <circle className="pitch-line" cx="60" cy="40" r="9.15" />
        <rect className="pitch-line" x="102" y="18" width="16" height="44" />
        <rect className="pitch-line" x="114" y="30" width="4" height="20" />
        <path className="pitch-line" d="M102 31.9a9.15 9.15 0 0 0 0 16.2" />
        <rect className="pitch-goal" x="118" y="36.34" width="2" height="7.32" />
        <rect className="pitch-line" x="2" y="18" width="16" height="44" />
        <rect className="pitch-line" x="2" y="30" width="4" height="20" />

        {currentLocation ? (
          <line className="shot-lane" x1={currentLocation.x} y1={currentLocation.y} x2="120" y2="40" />
        ) : null}

        {pathPoints ? <polyline className="goal-path" points={pathPoints} /> : null}

        {path.map((frame, index) => (
          <circle
            className={index === path.length - 1 ? "phase-dot active" : "phase-dot"}
            cx={frame.x}
            cy={frame.y}
            key={`${frame.event_id}-${index}`}
            r={index === path.length - 1 ? 1.7 : 1.05}
          />
        ))}

      </svg>

      {scenePlayers.map((player) => (
        <div
          className={`animated-player ${player.type}${player.synthetic ? " synthetic" : ""}`}
          key={player.id}
          style={pitchStyle(player)}
          title={player.player}
          aria-label={`${player.label} ${player.player}`}
        >
          <span>{player.label}</span>
        </div>
      ))}

      {currentLocation ? (
        <div className="animated-ball" style={pitchStyle(currentLocation)} aria-label="Ball">
          <span />
        </div>
      ) : null}
    </div>
  );
}

function ModelLiveCards({ predictions }) {
  const available = MODEL_OPTIONS.filter((model) => predictions?.[model.id]);

  return (
    <div className="model-live-grid" aria-label="Live model xG">
      {available.map((model) => {
        const value = Number(predictions[model.id]?.xg);
        const pct = Number.isFinite(value) ? Math.max(0, Math.min(100, value * 100)) : 0;
        return (
          <div className={`live-model-card ${model.id}`} key={model.id}>
            <span>{model.label}</span>
            <strong>{formatProbability(value)}</strong>
            <div className="xg-bar" aria-hidden="true">
              <span style={{ width: `${pct}%` }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function XgTimeline({ frames, frameIndex }) {
  return (
    <section className="xg-timeline" aria-label="xG timeline">
      <div className="panel-heading tight">
        <div>
          <p className="section-kicker">Live trace</p>
          <h2>xG through phase</h2>
        </div>
      </div>
      <div className="timeline-stack">
        {MODEL_OPTIONS.map((model) => (
          <div className="timeline-row" key={model.id}>
            <span>{model.label}</span>
            <div className="timeline-track" style={{ "--frame-count": Math.max(frames.length, 1) }}>
              {frames.map((frame, index) => {
                const xg = Number(frame.predictions?.[model.id]?.xg);
                const height = Number.isFinite(xg) ? Math.max(7, Math.min(100, xg * 100)) : 0;
                return (
                  <i
                    className={index === frameIndex ? "active" : ""}
                    key={`${model.id}-${frame.event_id}-${index}`}
                    style={{ height: `${height}%` }}
                  />
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function GoalsBrowser({ apiRequest, onApiBaseChange }) {
  const [goals, setGoals] = useState([]);
  const [selectedGoalId, setSelectedGoalId] = useState("");
  const [detail, setDetail] = useState(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [query, setQuery] = useState("");
  const [teamFilter, setTeamFilter] = useState("all");
  const [patternFilter, setPatternFilter] = useState("all");
  const [sortMode, setSortMode] = useState("time");
  const [isPlaying, setIsPlaying] = useState(false);
  const [listStatus, setListStatus] = useState("loading");
  const [detailStatus, setDetailStatus] = useState("idle");
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    setListStatus("loading");
    apiRequest("/api/goals")
      .then(({ data, baseUrl }) => {
        if (cancelled) return;
        const nextGoals = data.goals ?? [];
        setGoals(nextGoals);
        setSelectedGoalId((current) => current || nextGoals[0]?.id || "");
        onApiBaseChange(baseUrl);
        setListStatus("success");
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err.message || "Could not load goals.");
        setListStatus("error");
      });
    return () => {
      cancelled = true;
    };
  }, [apiRequest, onApiBaseChange]);

  useEffect(() => {
    if (!selectedGoalId) return undefined;
    let cancelled = false;
    setDetailStatus("loading");
    setFrameIndex(0);
    setIsPlaying(false);
    apiRequest(`/api/goals/${selectedGoalId}`)
      .then(({ data, baseUrl }) => {
        if (cancelled) return;
        setDetail(data);
        setError(data.error ? "Goal was not found in the event files." : "");
        onApiBaseChange(baseUrl);
        setDetailStatus(data.error ? "error" : "success");
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err.message || "Could not load the selected goal.");
        setDetail(null);
        setDetailStatus("error");
      });
    return () => {
      cancelled = true;
    };
  }, [apiRequest, onApiBaseChange, selectedGoalId]);

  const frames = detail?.frames ?? [];
  const freezePositions = detail?.freeze_positions ?? [];
  const currentFrame = frames[Math.min(frameIndex, Math.max(frames.length - 1, 0))];
  const selectedGoal = detail?.goal ?? goals.find((goal) => goal.id === selectedGoalId);

  useEffect(() => {
    if (!isPlaying || frames.length <= 1) return undefined;
    const interval = window.setInterval(() => {
      setFrameIndex((current) => {
        if (current >= frames.length - 1) {
          setIsPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 700);
    return () => window.clearInterval(interval);
  }, [frames.length, isPlaying]);

  const teamOptions = useMemo(() => {
    return [...new Set(goals.map((goal) => goal.team).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  }, [goals]);

  const patternOptions = useMemo(() => {
    return [...new Set(goals.map((goal) => goal.play_pattern).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  }, [goals]);

  const filteredGoals = useMemo(() => {
    const term = query.trim().toLowerCase();
    const filtered = goals.filter((goal) => {
      const haystack =
        `${goal.player} ${goal.team} ${goal.match} ${goal.stage} ${goal.match_file} ${goal.body_part} ${goal.technique} ${goal.play_pattern}`.toLowerCase();
      const matchesSearch = !term || haystack.includes(term);
      const matchesTeam = teamFilter === "all" || goal.team === teamFilter;
      const matchesPattern = patternFilter === "all" || goal.play_pattern === patternFilter;
      return matchesSearch && matchesTeam && matchesPattern;
    });

    return [...filtered].sort((a, b) => {
      if (sortMode === "xg") return Number(b.statsbomb_xg ?? 0) - Number(a.statsbomb_xg ?? 0);
      if (sortMode === "minute") return (a.minute ?? 0) - (b.minute ?? 0) || (a.second ?? 0) - (b.second ?? 0);
      return (
        String(a.match_file).localeCompare(String(b.match_file)) ||
        (a.minute ?? 0) - (b.minute ?? 0) ||
        (a.second ?? 0) - (b.second ?? 0)
      );
    });
  }, [goals, patternFilter, query, sortMode, teamFilter]);

  function resetFilters() {
    setQuery("");
    setTeamFilter("all");
    setPatternFilter("all");
    setSortMode("time");
  }

  const activeFilterCount = [teamFilter !== "all", patternFilter !== "all", sortMode !== "time"].filter(Boolean).length;
  const filterSummary = activeFilterCount ? `${activeFilterCount} active` : "Team, pattern, sort";
  const phaseLabel = currentFrame ? `${currentFrame.type} · ${currentFrame.player}` : "--";
  const progress = frames.length ? safePercent(frameIndex + 1, frames.length) : 0;

  return (
    <section className="goals-page">
      <aside className="goals-list-panel" tabIndex={0}>
        <div className="panel-heading tight">
          <div>
            <p className="section-kicker">Champions League</p>
            <h2>Goals</h2>
          </div>
          <span className="count-chip">{filteredGoals.length}/{goals.length}</span>
        </div>

        <section className="goal-filters" aria-label="Goal filters">
          <div className="filter-heading">
            <span>
              <Filter size={16} aria-hidden="true" />
              Filters
            </span>
            <button className="filter-reset" type="button" onClick={resetFilters}>
              <RotateCcw size={14} aria-hidden="true" />
              Reset
            </button>
          </div>

          <label className="goal-search">
            <Search size={16} aria-hidden="true" />
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search match, player, team" />
          </label>

          <details className="advanced-filters">
            <summary>
              <span>More filters</span>
              <em>{filterSummary}</em>
            </summary>
            <div className="filter-grid">
              <label>
                <span>Team</span>
                <select value={teamFilter} onChange={(event) => setTeamFilter(event.target.value)}>
                  <option value="all">All teams</option>
                  {teamOptions.map((team) => (
                    <option key={team} value={team}>
                      {team}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span>Pattern</span>
                <select value={patternFilter} onChange={(event) => setPatternFilter(event.target.value)}>
                  <option value="all">All patterns</option>
                  {patternOptions.map((pattern) => (
                    <option key={pattern} value={pattern}>
                      {pattern}
                    </option>
                  ))}
                </select>
              </label>
              <label className="filter-grid-full">
                <span>Sort</span>
                <select value={sortMode} onChange={(event) => setSortMode(event.target.value)}>
                  <option value="time">Match order</option>
                  <option value="minute">Minute</option>
                  <option value="xg">StatsBomb xG</option>
                </select>
              </label>
            </div>
          </details>
        </section>

        <div className="goals-list" aria-label="Goal list">
          {listStatus === "loading" ? (
            <div className="loading-row">
              <Loader2 className="spin" size={18} aria-hidden="true" />
              Loading goals
            </div>
          ) : null}
          {filteredGoals.map((goal) => (
            <button
              className={selectedGoalId === goal.id ? "goal-list-item active" : "goal-list-item"}
              key={goal.id}
              type="button"
              onClick={() => setSelectedGoalId(goal.id)}
            >
              <span className="goal-context-row">
                <strong>{goal.match ?? goal.match_file}</strong>
                <small>{goal.stage ?? "League phase"}</small>
                <em>{goalNumberLabel(goal)}</em>
              </span>
              <span className="goal-row-main">
                <strong>{goal.player}</strong>
                <span>{goal.team}</span>
              </span>
              <span className="goal-row-meta">
                {formatClock(goal)} · {goal.frame_count} steps · {formatProbability(goal.statsbomb_xg)} SB
              </span>
            </button>
          ))}
        </div>
      </aside>

      <section className="goal-stage">
        <div className="panel-heading">
          <div>
            <p className="section-kicker">{selectedGoal ? `${selectedGoal.stage ?? "League phase"} · ${goalNumberLabel(selectedGoal)}` : "Goal phase"}</p>
            <h2>{selectedGoal ? selectedGoal.match ?? selectedGoal.player : "Select a goal"}</h2>
          </div>
          <span className="status-pill online">
            <Trophy size={16} aria-hidden="true" />
            {filteredGoals.length} shown
          </span>
        </div>

        {error ? <p className="error-text">{error}</p> : null}

        {detailStatus === "loading" ? (
          <div className="stage-empty">
            <Loader2 className="spin" size={22} aria-hidden="true" />
            Loading phase
          </div>
        ) : (
          <>
            {selectedGoal ? (
              <div className="selected-goal-strip">
                <div>
                  <span>Meci</span>
                  <strong>{selectedGoal.match ?? selectedGoal.match_file}</strong>
                </div>
                <div>
                  <span>Etapa</span>
                  <strong>{selectedGoal.stage ?? "League phase"}</strong>
                </div>
                <div>
                  <span>Gol</span>
                  <strong>{goalNumberLabel(selectedGoal)}</strong>
                </div>
                <div>
                  <span>Marcator</span>
                  <strong>{selectedGoal.player} · {formatClock(selectedGoal)}</strong>
                </div>
              </div>
            ) : null}

            <GoalPhasePitch frames={frames} frameIndex={frameIndex} freezePositions={freezePositions} />

            <div className="goal-controls">
              <button
                className="icon-button"
                type="button"
                aria-label="Previous event"
                disabled={frameIndex <= 0}
                onClick={() => setFrameIndex((current) => Math.max(0, current - 1))}
              >
                <ChevronLeft size={18} aria-hidden="true" />
              </button>
              <button
                className="icon-button"
                type="button"
                aria-label={isPlaying ? "Pause phase" : "Play phase"}
                disabled={frames.length <= 1}
                onClick={() => setIsPlaying((current) => !current)}
              >
                {isPlaying ? <Pause size={18} aria-hidden="true" /> : <Play size={18} aria-hidden="true" />}
              </button>
              <label className="scrubber-field">
                <span>Step {frames.length ? frameIndex + 1 : 0} / {frames.length}</span>
                <input
                  aria-label="Phase step"
                  disabled={!frames.length}
                  max={Math.max(frames.length - 1, 0)}
                  min="0"
                  onChange={(event) => {
                    setFrameIndex(Number(event.target.value));
                    setIsPlaying(false);
                  }}
                  type="range"
                  value={frameIndex}
                />
              </label>
              <button
                className="icon-button"
                type="button"
                aria-label="Next event"
                disabled={frameIndex >= frames.length - 1}
                onClick={() => setFrameIndex((current) => Math.min(frames.length - 1, current + 1))}
              >
                <ChevronRight size={18} aria-hidden="true" />
              </button>
            </div>

            <div className="phase-progress" aria-hidden="true">
              <span style={{ width: `${progress}%` }} />
            </div>

            <div className="event-strip">
              <div>
                <span>Event</span>
                <strong>{phaseLabel}</strong>
              </div>
              <div>
                <span>Clock</span>
                <strong>{currentFrame ? formatClock(currentFrame) : "--"}</strong>
              </div>
              <div>
                <span>Location</span>
                <strong>
                  {currentFrame ? `${Number(currentFrame.x).toFixed(1)}, ${Number(currentFrame.y).toFixed(1)}` : "--"}
                </strong>
              </div>
            </div>

            <ModelLiveCards predictions={currentFrame?.predictions ?? {}} />
            <XgTimeline frames={frames} frameIndex={frameIndex} />
          </>
        )}
      </section>
    </section>
  );
}
