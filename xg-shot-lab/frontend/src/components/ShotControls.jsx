import { Crosshair, Footprints, Goal, ShieldAlert, UserRoundCheck, Zap } from "lucide-react";

const OPTIONS = {
  body_part: ["Right Foot", "Left Foot", "Head", "Other"],
  technique: ["Normal", "Volley", "Half Volley", "Lob", "Backheel", "Diving Header", "Overhead Kick"],
  play_pattern: ["Regular Play", "From Corner", "From Free Kick", "From Throw In", "Fast Break", "Set Piece", "Other"],
  keeper_position: ["Central", "Near Post", "Far Post", "Advanced", "Set", "Unsighted"],
};

function SelectField({ icon: Icon, label, value, onChange, options }) {
  return (
    <label className="field">
      <span>
        <Icon size={16} aria-hidden="true" />
        {label}
      </span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    </label>
  );
}

function NumberField({ label, value, max, onChange }) {
  return (
    <label className="field compact-field">
      <span>{label}</span>
      <input
        type="number"
        min="0"
        max={max}
        step="0.1"
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

function Toggle({ icon: Icon, label, checked, onChange }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span className="toggle-ui" aria-hidden="true" />
      <span className="toggle-label">
        <Icon size={16} aria-hidden="true" />
        {label}
      </span>
    </label>
  );
}

export default function ShotControls({ features, onChange }) {
  return (
    <section className="control-panel">
      <div className="panel-heading tight">
        <div>
          <p className="section-kicker">Model features</p>
          <h2>Shot context</h2>
        </div>
      </div>

      <div className="coordinate-grid">
        <NumberField label="x" value={features.x} max="120" onChange={(x) => onChange({ x })} />
        <NumberField label="y" value={features.y} max="80" onChange={(y) => onChange({ y })} />
      </div>

      <div className="control-stack">
        <SelectField
          icon={Footprints}
          label="Body part"
          value={features.body_part}
          options={OPTIONS.body_part}
          onChange={(body_part) => onChange({ body_part })}
        />
        <SelectField
          icon={Zap}
          label="Technique"
          value={features.technique}
          options={OPTIONS.technique}
          onChange={(technique) => onChange({ technique })}
        />
        <SelectField
          icon={Crosshair}
          label="Play pattern"
          value={features.play_pattern}
          options={OPTIONS.play_pattern}
          onChange={(play_pattern) => onChange({ play_pattern })}
        />
        <SelectField
          icon={Goal}
          label="Keeper"
          value={features.keeper_position}
          options={OPTIONS.keeper_position}
          onChange={(keeper_position) => onChange({ keeper_position })}
        />
      </div>

      <div className="toggle-grid">
        <Toggle
          icon={ShieldAlert}
          label="Under pressure"
          checked={features.under_pressure}
          onChange={(under_pressure) => onChange({ under_pressure })}
        />
        <Toggle
          icon={UserRoundCheck}
          label="1v1"
          checked={features.one_on_one}
          onChange={(one_on_one) => onChange({ one_on_one })}
        />
        <Toggle icon={Zap} label="First time" checked={features.first_time} onChange={(first_time) => onChange({ first_time })} />
      </div>
    </section>
  );
}
