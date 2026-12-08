import React, { useState } from "react";

// Deterministic gradient per title so the same item always gets the same "poster".
const PALETTE = [
  ["#8b5cf6", "#22d3ee"], ["#f472b6", "#8b5cf6"], ["#22d3ee", "#34d399"], ["#fbbf24", "#f472b6"],
  ["#6366f1", "#0ea5e9"], ["#34d399", "#6366f1"], ["#fb7185", "#fbbf24"], ["#0ea5e9", "#a78bfa"],
];

function hash(s) {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
  return Math.abs(h);
}

function initials(title) {
  const words = String(title).replace(/\(.*?\)/g, "").replace(/^(The|A|An)\s+/i, "").split(/[\s:,-]+/).filter(Boolean);
  return (words[0]?.[0] || "?") + (words[1]?.[0] || "");
}

function Art({ item, rank }) {
  // missing covers (404 / 1x1 placeholder) fall back to the gradient art
  const [imgOk, setImgOk] = useState(Boolean(item.image_url));
  const [a, b] = PALETTE[hash(item.title || item.item_id) % PALETTE.length];
  const src = item.image_url || null;
  return (
    <div className="poster-art" style={{ background: `linear-gradient(150deg, ${a}, ${b})` }}>
      {!imgOk && <span className="initials">{initials(item.title || "")}</span>}
      {src && imgOk && (
        <img
          src={src}
          alt=""
          loading="lazy"
          onLoad={(e) => e.currentTarget.naturalWidth < 10 && setImgOk(false)}
          onError={() => setImgOk(false)}
        />
      )}
      {rank != null && <span className="rank">#{rank}</span>}
      {item.year && <span className="year">{Math.round(item.year)}</span>}
    </div>
  );
}

export function Poster({ item, rank, score, maxScore, highlight, showReason = true }) {
  const pct = maxScore ? Math.max(4, Math.min(100, (score / maxScore) * 100)) : null;
  return (
    <div className={`poster ${highlight ? "hit" : ""}`} title={item.title}>
      <Art item={item} rank={rank} />
      <div className="poster-body">
        <div className="poster-title">{item.title}</div>
        <div className="poster-meta">{(item.genres || "").replaceAll("|", " · ")}</div>
        {showReason && item.reason && <div className="poster-reason">↳ {item.reason}</div>}
        {pct != null && (
          <div className="score-bar" title={`score ${Number(score).toFixed(3)}`}>
            <span style={{ width: `${pct}%` }} />
          </div>
        )}
      </div>
    </div>
  );
}

/** Horizontal, scroll-snapping row of posters. */
export default function Shelf({ title, hint, items, scoreKey = "score", highlight, showReason = true }) {
  if (!items) return null;
  const scores = items.map((it) => Number(it[scoreKey]) || 0);
  const min = Math.min(...scores, 0);
  const max = Math.max(...scores.map((s) => s - min), 1e-9);
  return (
    <section className="shelf">
      {(title || hint) && (
        <div className="shelf-head">
          {title && <h2>{title}</h2>}
          {hint && <span className="hint">{hint}</span>}
        </div>
      )}
      {items.length === 0 ? (
        <p className="loading-text">Немає результатів.</p>
      ) : (
        <div className="shelf-row">
          {items.map((it, i) => (
            <Poster
              key={it.item_id}
              item={it}
              rank={i + 1}
              score={(Number(it[scoreKey]) || 0) - min}
              maxScore={max}
              highlight={highlight?.has(it.item_id)}
              showReason={showReason}
            />
          ))}
        </div>
      )}
    </section>
  );
}
