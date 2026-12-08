import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";
import MetricCard from "../components/MetricCard.jsx";
import Hero from "../components/Hero.jsx";

const DOMAIN_EMOJI = { movies: "🎬", books: "📚" };

const fmtInt = (v) => (v == null ? "—" : Number(v).toLocaleString("uk-UA"));
const pct = (v, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);

export default function DataPage({ source, labels, onDatasetChanged }) {
  const [version, setVersion] = useState(0);
  const loaded = source?.loaded;

  const changed = () => {
    setVersion((v) => v + 1);
    onDatasetChanged();
  };

  return (
    <>
      <Hero
        eyebrow="01 · дані"
        title="Дані та розвідувальний аналіз"
        stats={loaded ? [
          ["користувачі", fmtInt(source.n_users)],
          [labels.items, fmtInt(source.n_items)],
          ["оцінки", fmtInt(source.n_interactions)],
          ["домен", `${DOMAIN_EMOJI[source.domain] || "🗂"} ${source.domain}`],
        ] : []}
      >
        Матриця «користувач × {labels.item}» розріджена, а популярність має довгий хвіст. Від цього залежить,
        чому одних лише популярних рекомендацій недостатньо і навіщо потрібна персоналізація.
      </Hero>
      <SourcePanel onLoaded={changed} source={source} />
      {loaded ? <EDA key={`${version}-${source.source}`} labels={labels} /> : (
        <div className="alert info">Оберіть джерело даних вище, щоб побачити аналіз.</div>
      )}
    </>
  );
}

function SourcePanel({ onLoaded, source }) {
  const [tab, setTab] = useState("presets");
  const [presets, setPresets] = useState([]);
  const [preset, setPreset] = useState("ml-latest-small");
  const [nUsers, setNUsers] = useState(2000);
  const [nItems, setNItems] = useState(1200);
  const [interFile, setInterFile] = useState(null);
  const [itemsFile, setItemsFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [done, setDone] = useState(null);

  useEffect(() => {
    api.presets().then((r) => {
      setPresets(r.presets);
      if (r.presets.some((p) => p.id === source?.source)) setPreset(source.source);
    }).catch(() => {});
  }, [source?.source]);

  const run = async (fn) => {
    setLoading(true);
    setError(null);
    setDone(null);
    try {
      const r = await fn();
      setDone(r);
      onLoaded();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const TABS = [
    { id: "presets", label: "Готові датасети", hint: "MovieLens · Book-Crossing" },
    { id: "synthetic", label: "Синтетичні", hint: "генератор смаків" },
    { id: "custom", label: "Свій CSV", hint: "user_id, item_id, rating" },
  ];

  return (
    <div className="card source-panel">
      <h2>Джерело даних</h2>
      <div className="source-tabs">
        {TABS.map((t) => (
          <button key={t.id} className={`source-tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>
            <span className="source-tab-label">{t.label}</span>
            <span className="source-tab-hint">{t.hint}</span>
          </button>
        ))}
      </div>

      {tab === "presets" && (
        <>
          <div className="preset-grid">
            {presets.map((p) => (
              <label key={p.id} className={`preset-card ${preset === p.id ? "selected" : ""}`}>
                <input type="radio" checked={preset === p.id} onChange={() => setPreset(p.id)} />
                <div>
                  <div className="preset-title">{DOMAIN_EMOJI[p.domain]} {p.label}</div>
                  <div className="preset-desc">{p.desc}</div>
                  <a className="preset-link" href={p.link} target="_blank" rel="noreferrer">
                    {p.source} ↗
                  </a>
                </div>
              </label>
            ))}
          </div>
          <button className="btn" disabled={loading} onClick={() => run(() => api.loadPreset(preset))}>
            {loading ? "Завантаження…" : "Завантажити датасет"}
          </button>
        </>
      )}

      {tab === "synthetic" && (
        <>
          <div className="two-col-form">
            <div className="field">
              <label>Користувачів</label>
              <input type="number" value={nUsers} min={200} max={20000} onChange={(e) => setNUsers(+e.target.value)} />
            </div>
            <div className="field">
              <label>Товарів</label>
              <input type="number" value={nItems} min={100} max={10000} onChange={(e) => setNItems(+e.target.value)} />
            </div>
          </div>
          <p className="loading-text">
            Кожен користувач має приховані жанрові вподобання, а товари — популярність із довгим хвостом.
            Тож модель має реальний сигнал, який можна відновити.
          </p>
          <button className="btn" disabled={loading} onClick={() => run(() => api.generateData(nUsers, nItems))}>
            {loading ? "Генерація…" : "Згенерувати"}
          </button>
        </>
      )}

      {tab === "custom" && (
        <>
          <div className="two-col-form">
            <div className="field">
              <label>Взаємодії (обовʼязково): user_id, item_id, rating [, timestamp]</label>
              <input type="file" accept=".csv" onChange={(e) => setInterFile(e.target.files[0])} />
            </div>
            <div className="field">
              <label>Товари (опційно): item_id, title [, genres, year, image_url]</label>
              <input type="file" accept=".csv" onChange={(e) => setItemsFile(e.target.files[0])} />
            </div>
          </div>
          <button className="btn" disabled={loading || !interFile} onClick={() => run(() => api.upload(interFile, itemsFile))}>
            {loading ? "Завантаження…" : "Завантажити CSV"}
          </button>
        </>
      )}

      {error && <div className="alert error" style={{ marginTop: 12 }}>{error}</div>}
      {done && (
        <div className="alert success" style={{ marginTop: 12 }}>
          Готово: {fmtInt(done.n_users)} користувачів, {fmtInt(done.n_items)} {done.labels?.items || "товарів"}, {fmtInt(done.n_interactions)} оцінок.
          Попередню модель скинуто — натренуйте нову.
        </div>
      )}
    </div>
  );
}

function EDA({ labels }) {
  const [d, setD] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([
      api.edaOverview(), api.edaRatings(), api.edaLongTail(), api.edaActivity(),
      api.edaGenres(), api.edaTimeline(), api.edaTopItems(),
    ])
      .then(([overview, ratings, tail, activity, genres, timeline, top]) =>
        setD({ overview, ratings, tail, activity, genres: genres.rows, timeline, top: top.rows }))
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!d) return <p className="loading-text">Обчислення статистик…</p>;
  const o = d.overview;

  return (
    <>
      <div className="grid-4" style={{ marginBottom: 16 }}>
        <MetricCard label="Розрідженість" value={pct(o.sparsity, 2)} />
        <MetricCard label="Середня оцінка" value={o.mean_rating.toFixed(2)} />
        <MetricCard label="Медіана оцінок / користувач" value={o.median_per_user} />
        <MetricCard label="Користувачів з < 20 оцінками" value={pct(o.cold_users_share)} />
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Довгий хвіст популярності</h2>
          <p className="loading-text">
            Топ-20% ({labels.items}) збирають <b>{d.tail.top20_share.toFixed(1)}%</b> усіх оцінок. Бейзлайн «популярне»
            рекомендує лише голову розподілу.
          </p>
          <Plot
            data={[
              { x: d.tail.item_rank_pct, y: d.tail.count, type: "scatter", mode: "lines", name: "оцінок на товар", fill: "tozeroy" },
              { x: d.tail.item_rank_pct, y: d.tail.cum_share, type: "scatter", mode: "lines", name: "кумулятивна частка, %", yaxis: "y2" },
            ]}
            layout={{
              xaxis: { title: "товари, відсортовані за популярністю (%)" },
              yaxis: { title: "к-сть оцінок", type: "log" },
              yaxis2: { overlaying: "y", side: "right", range: [0, 100], showgrid: false, title: "%" },
              legend: { orientation: "h", y: -0.25 },
            }}
          />
        </div>
        <div className="card">
          <h2>Розподіл оцінок</h2>
          <Plot
            data={[{ x: d.ratings.ratings, y: d.ratings.counts, type: "bar", marker: { color: "#8b5cf6" } }]}
            layout={{ xaxis: { title: "оцінка", dtick: 0.5 }, yaxis: { title: "к-сть" } }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Активність користувачів</h2>
          <p className="loading-text">
            Медіана {d.activity.quantiles[50]} оцінок, 90-й перцентиль {d.activity.quantiles[90]}. Неактивним
            користувачам (холодний старт) колаборативна фільтрація допомагає найменше.
          </p>
          <Plot
            data={[{ x: d.activity.bins, y: d.activity.counts, type: "bar", marker: { color: "#22d3ee" } }]}
            layout={{ xaxis: { title: "оцінок на користувача (лог-біни)" }, yaxis: { title: "користувачів" } }}
          />
        </div>
        <div className="card">
          <h2>{labels.category === "автор" ? "Топ-20 авторів" : "Жанри"}: обсяг і середня оцінка</h2>
          <Plot
            data={[
              { x: d.genres.slice(0, 20).map((g) => g.genre), y: d.genres.slice(0, 20).map((g) => g.n_interactions), type: "bar", name: "оцінок" },
              { x: d.genres.slice(0, 20).map((g) => g.genre), y: d.genres.slice(0, 20).map((g) => g.mean_rating), type: "scatter", mode: "markers+lines", name: "середня", yaxis: "y2" },
            ]}
            layout={{
              yaxis: { title: "оцінок" },
              yaxis2: { overlaying: "y", side: "right", showgrid: false, title: "середня оцінка" },
              legend: { orientation: "h", y: -0.35 },
              margin: { b: 90 },
            }}
          />
        </div>
      </div>

      {d.timeline.periods.length > 0 && (
        <div className="card">
          <h2>Активність у часі</h2>
          <Plot
            data={[{ x: d.timeline.periods, y: d.timeline.counts, type: "scatter", mode: "lines", line: { color: "#f472b6" } }]}
            layout={{ yaxis: { title: "оцінок за місяць" } }}
            style={{ height: 280 }}
          />
        </div>
      )}

      <div className="card">
        <h2>Найпопулярніші: {labels.items}</h2>
        <div className="table-wrap" style={{ maxHeight: 420 }}>
          <table>
            <thead>
              <tr><th>#</th><th>назва</th><th>{labels.category}</th><th>оцінок</th><th>середня</th></tr>
            </thead>
            <tbody>
              {d.top.map((r, i) => (
                <tr key={r.item_id}>
                  <td className="num">{i + 1}</td>
                  <td>{r.title}</td>
                  <td>{r.genres}</td>
                  <td className="num">{fmtInt(r.n_ratings)}</td>
                  <td className="num">{r.mean_rating.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
