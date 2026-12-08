import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";
import Hero from "../components/Hero.jsx";
import Shelf, { Poster } from "../components/Shelf.jsx";

export default function ExplorePage({ modelStatus, labels }) {
  return (
    <>
      <Hero eyebrow="04 · аналітика" title="Схожі та простір ембедінгів">
        Item-to-item: косинусна схожість SVD-векторів через FAISS («з цим також дивляться/читають»). Карта —
        PCA-проєкція векторів. Позиції, які оцінюють ті самі люди, опиняються поруч.
      </Hero>
      {!modelStatus.trained ? (
        <div className="alert info">Модель ще не натренована.</div>
      ) : (
        <>
          <SimilarItems labels={labels} />
          <EmbeddingMap labels={labels} />
        </>
      )}
    </>
  );
}

function SimilarItems({ labels }) {
  const [q, setQ] = useState("");
  const [found, setFound] = useState([]);
  const [selected, setSelected] = useState(null);
  const [res, setRes] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    const t = setTimeout(() => api.searchItems(q, 30).then((r) => {
      setFound(r.items);
      if (!selected && r.items.length) setSelected(r.items[0].item_id);
    }).catch(() => {}), 250);
    return () => clearTimeout(t);
  }, [q]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!selected) return;
    setError(null);
    api.similar(selected, 14).then(setRes).catch((e) => setError(e.message));
  }, [selected]);

  return (
    <div className="split-main" style={{ marginBottom: 20 }}>
      <div className="card">
        <h2>Оберіть: {labels.item}</h2>
        <div className="field">
          <input type="text" value={q} placeholder="пошук за назвою…" onChange={(e) => setQ(e.target.value)} />
        </div>
        <div className="table-wrap" style={{ maxHeight: 380 }}>
          <table>
            <tbody>
              {found.map((it) => (
                <tr
                  key={it.item_id}
                  onClick={() => setSelected(it.item_id)}
                  style={{ cursor: "pointer", background: selected === it.item_id ? "rgba(139,92,246,0.18)" : undefined }}
                >
                  <td>{it.title}<div className="rec-meta">{(it.genres || "").replaceAll("|", ", ")}</div></td>
                  <td className="num">{it.n_ratings}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div>
        {error && <div className="alert error">{error}</div>}
        {res && (
          <div style={{ display: "grid", gridTemplateColumns: "168px 1fr", gap: 18, alignItems: "start" }}>
            <div>
              <p className="loading-text" style={{ marginTop: 0 }}>Обрано</p>
              <Poster item={res.item} showReason={false} />
            </div>
            <div style={{ minWidth: 0 }}>
              <Shelf
                title="Схожі за смаком аудиторії"
                hint="косинусна схожість ембедінгів"
                items={res.similar}
                scoreKey="similarity"
                showReason={false}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function EmbeddingMap({ labels }) {
  const [points, setPoints] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.embeddingMap(1500).then((r) => setPoints(r.points)).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!points) return <p className="loading-text">Побудова карти…</p>;

  // books: "genre" = author -> too many groups; keep the top 12, rest "інші"
  const counts = {};
  points.forEach((p) => { counts[p.genre] = (counts[p.genre] || 0) + 1; });
  const top = new Set(Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([g]) => g));
  const byGenre = {};
  points.forEach((p) => {
    const g = top.has(p.genre) ? p.genre : "інші";
    (byGenre[g] = byGenre[g] || []).push(p);
  });
  const traces = Object.entries(byGenre)
    .sort((a, b) => (a[0] === "інші") - (b[0] === "інші") || b[1].length - a[1].length)
    .map(([g, ps]) => ({
      x: ps.map((p) => p.x),
      y: ps.map((p) => p.y),
      text: ps.map((p) => `${p.title}<br>${p.n_ratings} оцінок`),
      name: g,
      type: "scattergl",
      mode: "markers",
      marker: {
        size: ps.map((p) => 4 + Math.min(10, Math.log1p(p.n_ratings))),
        opacity: g === "інші" ? 0.25 : 0.8,
        ...(g === "інші" ? { color: "#636b8f" } : {}),
      },
      hovertemplate: "%{text}<extra>%{fullData.name}</extra>",
    }));

  return (
    <div className="card">
      <h2>Карта ембедінгів (PCA 2D) · колір — {labels.category === "автор" ? "автор (топ-12)" : "перший жанр"}</h2>
      <p className="loading-text">
        Розмір точки залежить від популярності. Клацніть пункт легенди, щоб сховати його або показати.
      </p>
      <Plot
        data={traces}
        layout={{ xaxis: { title: "PC1", zeroline: false }, yaxis: { title: "PC2", zeroline: false }, legend: { font: { size: 10 } } }}
        style={{ height: 560 }}
      />
    </div>
  );
}
