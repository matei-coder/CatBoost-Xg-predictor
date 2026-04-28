import { LayoutDashboard, Trophy } from "lucide-react";

const NAV_ITEMS = [
  { id: "board", label: "Position board", icon: LayoutDashboard },
  { id: "goals", label: "Goals browser", icon: Trophy },
];

export default function Sidebar({ activePage, onNavigate }) {
  return (
    <aside className="sidebar" aria-label="Workspace navigation">
      <div className="brand-lockup">
        <div className="brand-mark">xG</div>
        <div>
          <strong>Shot Lab</strong>
          <span>Model workspace</span>
        </div>
      </div>

      <nav className="nav-stack">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
          <button
            className={activePage === id ? "nav-item active" : "nav-item"}
            key={id}
            type="button"
            onClick={() => onNavigate(id)}
          >
            <Icon size={18} aria-hidden="true" />
            {label}
          </button>
        ))}
      </nav>
    </aside>
  );
}
