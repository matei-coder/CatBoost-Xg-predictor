const PITCH = { width: 120, height: 80 };

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

export default function ShotPitch({ x, y, onSelect }) {
  function handlePointer(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    const px = clamp((event.clientX - rect.left) / rect.width, 0, 1);
    const py = clamp((event.clientY - rect.top) / rect.height, 0, 1);

    onSelect({
      x: Number((px * PITCH.width).toFixed(1)),
      y: Number((py * PITCH.height).toFixed(1)),
    });
  }

  return (
    <div className="pitch-wrap">
      <svg
        className="pitch"
        viewBox={`0 0 ${PITCH.width} ${PITCH.height}`}
        role="img"
        aria-label="Soccer pitch shot selector"
        onPointerDown={handlePointer}
      >
        <defs>
          <linearGradient id="pitchTone" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0%" stopColor="#176c58" />
            <stop offset="52%" stopColor="#0d5b4b" />
            <stop offset="100%" stopColor="#0a433d" />
          </linearGradient>
          <pattern id="mow" width="12" height="80" patternUnits="userSpaceOnUse">
            <rect width="6" height="80" fill="rgba(255,255,255,0.045)" />
          </pattern>
          <filter id="shotGlow" x="-100%" y="-100%" width="300%" height="300%">
            <feGaussianBlur stdDeviation="2.6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <rect width="120" height="80" rx="2" fill="url(#pitchTone)" />
        <rect width="120" height="80" fill="url(#mow)" />
        <rect x="2" y="2" width="116" height="76" fill="none" stroke="rgba(233,255,246,0.88)" strokeWidth="0.9" />
        <line x1="60" y1="2" x2="60" y2="78" stroke="rgba(233,255,246,0.55)" strokeWidth="0.7" />
        <circle cx="60" cy="40" r="9.15" fill="none" stroke="rgba(233,255,246,0.5)" strokeWidth="0.7" />
        <circle cx="60" cy="40" r="0.75" fill="rgba(233,255,246,0.85)" />

        <rect x="102" y="18" width="16" height="44" fill="none" stroke="rgba(233,255,246,0.82)" strokeWidth="0.8" />
        <rect x="114" y="30" width="4" height="20" fill="none" stroke="rgba(233,255,246,0.82)" strokeWidth="0.8" />
        <circle cx="108" cy="40" r="0.8" fill="rgba(233,255,246,0.86)" />
        <path d="M102 31.9a9.15 9.15 0 0 0 0 16.2" fill="none" stroke="rgba(233,255,246,0.62)" strokeWidth="0.7" />
        <rect x="118" y="36.34" width="2.2" height="7.32" fill="#ecfdf5" opacity="0.9" />

        <rect x="2" y="18" width="16" height="44" fill="none" stroke="rgba(233,255,246,0.32)" strokeWidth="0.7" />
        <rect x="2" y="30" width="4" height="20" fill="none" stroke="rgba(233,255,246,0.32)" strokeWidth="0.7" />

        <line x1={x} y1={y} x2="120" y2="40" stroke="rgba(255,214,102,0.72)" strokeWidth="0.55" strokeDasharray="1.4 1.6" />
        <circle cx={x} cy={y} r="3.2" fill="#ffd166" filter="url(#shotGlow)" />
        <circle cx={x} cy={y} r="1.15" fill="#20180c" />
      </svg>
    </div>
  );
}
