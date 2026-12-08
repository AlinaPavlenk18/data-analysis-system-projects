import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";
import Hero from "../components/Hero.jsx";
import Shelf from "../components/Shelf.jsx";

const STRAT_ORDER = ["hybrid", "svd", "popularity"];
const STRAT_HINTS = {
  hybrid: "FAISS-кандидати, переранжовані LGBMRanker",
  svd: "чиста колаборативна схожість",
  popularity: "бейзлайн: однаково для всіх",
};

export default function RecommendPage({ modelStatus, labels }) {
  const [mode, setMode] = useState("user");

  return (
    <>
      <Hero
        eyebrow="03 · рекомендації"
        title="Персональні рекомендації"
        stats={modelStatus.trained && modelStatus.metrics?.hybrid ? [
          ["NDCG гібрид", modelStatus.metrics.hybrid.ndcg.toFixed(4)],
          ["hit rate", `${(modelStatus.metrics.hybrid.hit_rate * 100).toFixed(1)}%`],
        ] : []}
      >
        Порівняйте три стратегії для одного користувача або змоделюйте нового читача чи глядача (холодний старт).
        Його вектор отримуємо через fold-in: u = Σ rᵢ · vᵢ.
      </Hero>
      {!modelStatus.trained ? (
        <div className="alert info">Модель ще не натренована. Перейдіть на вкладку «Тренування» і натисніть Train Model.</div>
      ) : (
        <>
          <div className="tabs">
            <button className={`tab-btn ${mode === "user" ? "active" : ""}`} onClick={() => setMode("user")}>
              Існуючий користувач
            </button>
            <button className={`tab-btn ${mode === "cold" ? "active" : ""}`} onClick={() => setMode("cold")}>
              Новий користувач (cold start)
            </button>
          </div>
          {mode === "user" ? <ExistingUser labels={labels} /> : <ColdStart labels={labels} />}
        </>
      )}
    </>
  );
}

function ExistingUser({ labels }) {
  const [users, setUsers] = useState([]);
  const [userId, setUserId] = useState("");
  const [k, setK] = useState(12);
  const [data, setData] = useState(null);
  const [history, setHistory] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.users(300).then((r) => {
      setUsers(r.users);
      if (r.users.length) setUserId(r.users[Math.floor(r.users.length / 3)].user_id);
    }).catch((e) => setError(e.message));
  }, []);

  const load = async () => {
    if (!userId) return;
    setLoading(true);
    setError(null);
    try {
      const [cmp, hist] = await Promise.all([api.compare(userId, k), api.userHistory(userId, 20)]);
      setData(cmp);
      setHistory(hist);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, [userId]); // eslint-disable-line react-hooks/exhaustive-deps

  const pickRandom = () => {
    if (users.length) setUserId(users[Math.floor(Math.random() * users.length)].user_id);
  };

  // items recommended by >= 2 strategies -> strategies agree
  const overlap = new Set();
  if (data) {
    const counts = {};
    STRAT_ORDER.forEach((s) => data.results[s].forEach((it) => { counts[it.item_id] = (counts[it.item_id] || 0) + 1; }));
    Object.entries(counts).forEach(([id, c]) => c > 1 && overlap.add(id));
  }

  return (
    <div className="split-main">
      <div className="card">
        <h2>Користувач</h2>
        <div className="field">
          <label>Від найактивніших до найменш активних</label>
          <select value={userId} onChange={(e) => setUserId(e.target.value)}>
            {users.map((u) => (
              <option key={u.user_id} value={u.user_id}>user {u.user_id} · {u.n_ratings} оцінок</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Рекомендацій на полицю</label>
          <input type="number" value={k} min={1} max={50} onChange={(e) => setK(Number(e.target.value))} />
        </div>
        <div className="btn-row">
          <button className="btn" disabled={loading} onClick={load}>{loading ? "…" : "Оновити"}</button>
          <button className="btn secondary" onClick={pickRandom}>🎲 Випадковий</button>
        </div>
        {error && <div className="alert error" style={{ marginTop: 12 }}>{error}</div>}

        {history && (
          <>
            <h2 style={{ marginTop: 22 }}>Профіль · {labels.category}</h2>
            <p className="loading-text" style={{ marginTop: 0 }}>Усього оцінок: {history.n_total}, зважено оцінкою.</p>
            <Plot
              data={[{
                labels: history.genre_profile.map((g) => g.genre),
                values: history.genre_profile.map((g) => g.share),
                type: "pie", hole: 0.6, textinfo: "percent", sort: false,
              }]}
              layout={{ showlegend: true, legend: { orientation: "h", y: -0.1, font: { size: 10 } }, margin: { l: 0, r: 0, t: 0, b: 0 } }}
              style={{ height: 280 }}
            />
            <h2 style={{ marginTop: 10 }}>Остання історія</h2>
            <div className="table-wrap" style={{ maxHeight: 260 }}>
              <table>
                <tbody>
                  {history.items.map((h) => (
                    <tr key={h.item_id}>
                      <td>{h.title}</td>
                      <td className="num">★ {h.rating}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>

      <div>
        {data ? (
          <>
            <p className="loading-text" style={{ marginTop: 0 }}>
              Зеленою рамкою позначено {labels.items}, які рекомендують щонайменше дві стратегії.
              Смужка внизу картки показує відносний скор у межах полиці.
            </p>
            {STRAT_ORDER.map((s) => (
              <Shelf
                key={s}
                title={data.labels[s]}
                hint={STRAT_HINTS[s]}
                items={data.results[s]}
                highlight={overlap}
                showReason={s !== "popularity"}
              />
            ))}
          </>
        ) : (
          <p className="loading-text">Завантаження…</p>
        )}
      </div>
    </div>
  );
}

function ColdStart({ labels }) {
  const [q, setQ] = useState("");
  const [found, setFound] = useState([]);
  const [picked, setPicked] = useState([]);
  const [recs, setRecs] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    const t = setTimeout(() => {
      api.searchItems(q, 24).then((r) => setFound(r.items)).catch(() => {});
    }, 250);
    return () => clearTimeout(t);
  }, [q]);

  const toggle = (it) =>
    setPicked((prev) => prev.some((p) => p.item_id === it.item_id)
      ? prev.filter((p) => p.item_id !== it.item_id)
      : [...prev, { ...it, rating: 5 }]);

  const setRating = (id, rating) => setPicked((prev) => prev.map((p) => (p.item_id === id ? { ...p, rating } : p)));

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      const payload = { item_ids: picked.map((p) => p.item_id), ratings: picked.map((p) => p.rating), k: 14 };
      const [hybrid, svd] = await Promise.all([
        api.coldStart({ ...payload, strategy: "hybrid" }),
        api.coldStart({ ...payload, strategy: "svd" }),
      ]);
      setRecs({ hybrid: hybrid.items, svd: svd.items });
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="split-main">
      <div className="card">
        <h2>1 · Що вам подобається?</h2>
        <div className="field">
          <label>Пошук за назвою</label>
          <input
            type="text" value={q} onChange={(e) => setQ(e.target.value)}
            placeholder={labels.item === "книга" ? "напр. Harry Potter, Tolkien…" : "напр. Matrix, Toy Story…"}
          />
        </div>
        <div className="chip-row" style={{ maxHeight: 200, overflowY: "auto", marginBottom: 14 }}>
          {found.map((it) => (
            <span
              key={it.item_id}
              className={`chip ${picked.some((p) => p.item_id === it.item_id) ? "selected" : ""}`}
              onClick={() => toggle(it)}
              title={it.genres}
            >
              {it.title}
            </span>
          ))}
        </div>

        <h2>2 · Ваші оцінки</h2>
        {picked.length === 0 && <p className="loading-text">Нічого не обрано.</p>}
        {picked.map((p) => (
          <div key={p.item_id} style={{ marginBottom: 10 }}>
            <span className="chip selected" onClick={() => toggle(p)}>{p.title} <span className="x">✕</span></span>
            <div className="btn-row" style={{ marginTop: 4 }}>
              <input
                type="range" min={0.5} max={5} step={0.5} value={p.rating}
                onChange={(e) => setRating(p.item_id, Number(e.target.value))}
                style={{ flex: 1, accentColor: "#8b5cf6" }}
              />
              <span className="rec-score">★ {p.rating.toFixed(1)}</span>
            </div>
          </div>
        ))}
        <button className="btn" disabled={loading || picked.length === 0} onClick={run}>
          {loading ? "…" : "Отримати рекомендації"}
        </button>
        {error && <div className="alert error" style={{ marginTop: 12 }}>{error}</div>}
      </div>
      <div>
        {recs ? (
          <>
            <Shelf title="Гібрид: FAISS + LGBMRanker" hint="для нового користувача" items={recs.hybrid} />
            <Shelf title="SVD + FAISS" hint="тільки fold-in вектор" items={recs.svd} />
          </>
        ) : (
          <div className="alert info">
            Оберіть кілька позицій ліворуч і поставте оцінки. Модель побудує вектор нового користувача без перетренування.
          </div>
        )}
      </div>
    </div>
  );
}
