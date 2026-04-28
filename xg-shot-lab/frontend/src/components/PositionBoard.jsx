import { useEffect, useRef, useState } from "react";
import { CircleDot, Goal, Plus, RotateCcw, Send, Shield, Trash2, UserRound } from "lucide-react";
import ShotControls from "./ShotControls.jsx";

const PITCH = { width: 120, height: 80 };
const TYPE_META = {
  ball: { label: "Ball", icon: CircleDot },
  attacker: { label: "Attacker", icon: UserRound },
  defender: { label: "Defender", icon: Shield },
  keeper: { label: "Goalkeeper", icon: Goal },
};

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function pointerToPitch(event, element) {
  const rect = element.getBoundingClientRect();
  return {
    x: Number((clamp((event.clientX - rect.left) / rect.width, 0, 1) * PITCH.width).toFixed(1)),
    y: Number((clamp((event.clientY - rect.top) / rect.height, 0, 1) * PITCH.height).toFixed(1)),
  };
}

function BoardMarker({ item, selected, onPointerDown }) {
  const Icon = TYPE_META[item.type]?.icon ?? UserRound;
  return (
    <button
      className={`board-marker ${item.type}${selected ? " selected" : ""}`}
      style={{ left: `${(item.x / PITCH.width) * 100}%`, top: `${(item.y / PITCH.height) * 100}%` }}
      type="button"
      onPointerDown={(event) => onPointerDown(event, item.id)}
      aria-label={`${TYPE_META[item.type]?.label ?? "Player"} at x ${item.x}, y ${item.y}`}
    >
      <Icon size={item.type === "ball" ? 14 : 16} aria-hidden="true" />
      <span>{item.shortLabel}</span>
    </button>
  );
}

export default function PositionBoard({
  items,
  selectedId,
  context,
  metrics,
  defensivePressure,
  status,
  onSelect,
  onMove,
  onAdd,
  onRemove,
  onReset,
  onContextChange,
  onSubmit,
}) {
  const pitchRef = useRef(null);
  const [draggingId, setDraggingId] = useState(null);
  const selected = items.find((item) => item.id === selectedId);

  useEffect(() => {
    if (!draggingId) return undefined;

    function handlePointerMove(event) {
      if (!pitchRef.current) return;
      onMove(draggingId, pointerToPitch(event, pitchRef.current));
    }

    function handlePointerUp() {
      setDraggingId(null);
    }

    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", handlePointerUp, { once: true });
    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handlePointerUp);
    };
  }, [draggingId, onMove]);

  function handlePointerDown(event, itemId) {
    event.preventDefault();
    event.stopPropagation();
    onSelect(itemId);
    setDraggingId(itemId);
    if (pitchRef.current) {
      onMove(itemId, pointerToPitch(event, pitchRef.current));
    }
  }

  function handlePitchPointerDown(event) {
    if (event.target !== event.currentTarget) return;
    onSelect(null);
  }

  return (
    <section className="board-layout">
      <div className="board-panel">
        <div className="panel-heading">
          <div>
            <p className="section-kicker">Interactive position input</p>
            <h2>Drag shot scene</h2>
          </div>
          <div className="board-actions">
            <button className="ghost-button compact" type="button" onClick={() => onAdd("attacker")}>
              <Plus size={16} aria-hidden="true" />
              Attacker
            </button>
            <button className="ghost-button compact" type="button" onClick={() => onAdd("defender")}>
              <Plus size={16} aria-hidden="true" />
              Defender
            </button>
            <button className="ghost-button compact" type="button" onClick={onReset}>
              <RotateCcw size={16} aria-hidden="true" />
              Reset
            </button>
          </div>
        </div>

        <div
          className="tactical-pitch"
          ref={pitchRef}
          onPointerDown={handlePitchPointerDown}
          role="application"
          aria-label="Drag players, goalkeeper, and ball on the pitch"
        >
          <svg className="tactical-lines" viewBox="0 0 120 80" aria-hidden="true">
            <rect x="2" y="2" width="116" height="76" />
            <line x1="60" y1="2" x2="60" y2="78" />
            <circle cx="60" cy="40" r="9.15" />
            <rect x="102" y="18" width="16" height="44" />
            <rect x="114" y="30" width="4" height="20" />
            <path d="M102 31.9a9.15 9.15 0 0 0 0 16.2" />
            <rect x="118" y="36.34" width="2" height="7.32" />
            <rect x="2" y="18" width="16" height="44" />
            <rect x="2" y="30" width="4" height="20" />
          </svg>

          {items.map((item) => (
            <BoardMarker
              item={item}
              key={item.id}
              selected={selectedId === item.id}
              onPointerDown={handlePointerDown}
            />
          ))}
        </div>

        <div className="board-footer">
          <div className="metric">
            <CircleDot size={18} aria-hidden="true" />
            <span>{metrics.distance}m</span>
            <small>distance</small>
          </div>
          <div className="metric">
            <Goal size={18} aria-hidden="true" />
            <span>{metrics.angle}°</span>
            <small>angle</small>
          </div>
          <div className="metric">
            <Shield size={18} aria-hidden="true" />
            <span>{defensivePressure.toFixed(2)}</span>
            <small>pressure</small>
          </div>
          <button className="primary-button submit-board" type="button" onClick={onSubmit} disabled={status === "loading"}>
            <Send size={18} aria-hidden="true" />
            {status === "loading" ? "Submitting" : "Submit positions"}
          </button>
        </div>
      </div>

      <aside className="board-rail">
        <section className="selection-panel">
          <div className="panel-heading tight">
            <div>
              <p className="section-kicker">Selected object</p>
              <h2>{selected ? selected.label : "Nothing selected"}</h2>
            </div>
            {selected && selected.type !== "ball" && selected.type !== "keeper" ? (
              <button className="icon-button" type="button" onClick={() => onRemove(selected.id)} aria-label="Remove selected player">
                <Trash2 size={17} aria-hidden="true" />
              </button>
            ) : null}
          </div>
          <div className="selection-grid">
            <span>x {selected ? selected.x.toFixed(1) : "--"}</span>
            <span>y {selected ? selected.y.toFixed(1) : "--"}</span>
          </div>
        </section>

        <ShotControls features={context} onChange={onContextChange} />
      </aside>
    </section>
  );
}
