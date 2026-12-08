import React from "react";

/** Page header with optional key numbers on the right. */
export default function Hero({ eyebrow, title, children, stats = [] }) {
  return (
    <div className="hero">
      <div className="page-header">
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p>{children}</p>
      </div>
      {stats.length > 0 && (
        <div className="hero-stats">
          {stats.map(([k, v]) => (
            <div className="hero-stat" key={k}>
              <div className="k">{k}</div>
              <div className="v">{v}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
