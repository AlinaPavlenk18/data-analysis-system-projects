import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";
import MetricCard from "../components/MetricCard.jsx";
import Hero from "../components/Hero.jsx";

const STRAT_COLORS = { popularity: "#64748b", svd: "#22d3ee", hybrid: "#8b5cf6" };
const METRICS = [
  ["ndcg", "NDCG"],
  ["recall", "Recall"],
  ["precision", "Precision"],
  ["hit_rate", "Hit rate"],
  ["map", "MAP"],
  ["coverage", "Покриття"],
];

export default function TrainingPage({ datasetReady, onTrained, source }) {
  const [p, setP] = useState({
    n_components: 32,
    candidate_k: 100,
    n_popular: 20,
    relevance_threshold: 4.0,
    test_ratio: 0.2,
    eval_k: 10,
    max_users: 3000,
  });
  const [rk, setRk] = useState({ n_estimators: 150, learning_rate: 0.05, num_leaves: 7, min_child_samples: 200 });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    api.modelReport().then((r) => r && r.metrics && setResult(r)).catch(() => {});
  }, []);

  const setNum = (setter) => (k) => (e) => setter((prev) => ({ ...prev, [k]: Number(e.target.value) }));
  const sp = setNum(setP);
  const sr = setNum(setRk);

  const handleTrain = async () => {
    setLoading(true);
    setError(null);
    try {
      const r = await api.train({ ...p, ranker_params: rk });
      setResult(r);
      onTrained();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <Hero
        eyebrow="02 · тренування"
        title="Тренування гібридної моделі"
        stats={result ? [
          [`NDCG@${result.info.eval_k} гібрид`, result.metrics.hybrid.ndcg.toFixed(4)],
          [`NDCG@${result.info.eval_k} SVD`, result.metrics.svd.ndcg.toFixed(4)],
          ["оцінка", result.quality.label],
          ["час", `${result.info.train_seconds} с`],
        ] : []}
      >
          <b>Етап 1:</b> TruncatedSVD будує ембедінги користувачів і товарів, а FAISS повертає топ-K кандидатів.{" "}
          <b>Етап 2:</b> LGBMRanker (lambdarank, групи = користувачі) переранжовує кандидатів за 10 ознаками.
          Оцінка часова: модель вчиться на минулому кожного користувача і прогнозує його майбутні оцінки.
          {source?.domain === "books" && " У Book-Crossing немає часу оцінок, тому відкладені оцінки обираються випадково (seed)."}
      </Hero>

      {!datasetReady && <div className="alert info">Спершу завантажте датасет на вкладці «Дані та EDA».</div>}

      <div className="grid-2">
        <div className="card">
          <h2>Етап 1 · кандидати (SVD + FAISS)</h2>
          <div className="two-col-form">
            <Field label="Розмірність ембедінгів" value={p.n_components} onChange={sp("n_components")} min={4} max={256} />
            <Field label="Кандидатів з FAISS (K)" value={p.candidate_k} onChange={sp("candidate_k")} min={10} max={500} />
            <Field label="+ популярних кандидатів" value={p.n_popular} onChange={sp("n_popular")} min={0} max={200} />
            <Field label="Поріг релевантності (оцінка ≥)" value={p.relevance_threshold} onChange={sp("relevance_threshold")} step={0.5} min={0.5} max={5} />
            <Field label="Частка тесту (останні оцінки)" value={p.test_ratio} onChange={sp("test_ratio")} step={0.05} min={0.05} max={0.5} />
            <Field label="K для метрик (@K)" value={p.eval_k} onChange={sp("eval_k")} min={1} max={50} />
          </div>
        </div>
        <div className="card">
          <h2>Етап 2 · LGBMRanker</h2>
          <div className="two-col-form">
            <Field label="n_estimators" value={rk.n_estimators} onChange={sr("n_estimators")} min={10} max={2000} />
            <Field label="learning_rate" value={rk.learning_rate} onChange={sr("learning_rate")} step={0.01} min={0.005} max={0.5} />
            <Field label="num_leaves" value={rk.num_leaves} onChange={sr("num_leaves")} min={2} max={255} />
            <Field label="min_child_samples" value={rk.min_child_samples} onChange={sr("min_child_samples")} min={1} max={2000} />
            <Field label="Макс. користувачів (швидкість)" value={p.max_users} onChange={sp("max_users")} min={100} max={50000} />
          </div>
          <p className="loading-text">
            Мітки для ранжувальника: 2 — користувач оцінив товар на ≥ порогу, 1 — оцінив нижче, 0 — не взаємодіяв.
          </p>
          <div className="btn-row">
            <button className="btn" disabled={loading || !datasetReady} onClick={handleTrain}>
              {loading ? "Тренування…" : "Train Model"}
            </button>
            {loading && <span className="loading-text">SVD → FAISS → LGBMRanker → оцінка…</span>}
          </div>
          {error && <div className="alert error" style={{ marginTop: 12 }}>{error}</div>}
        </div>
      </div>

      {result && <Results r={result} />}
    </>
  );
}

function Field({ label, value, onChange, step = 1, min, max }) {
  return (
    <div className="field">
      <label>{label}</label>
      <input type="number" value={value} onChange={onChange} step={step} min={min} max={max} />
    </div>
  );
}

function Results({ r }) {
  const k = r.info.eval_k;
  const strategies = ["popularity", "svd", "hybrid"];
  const labels = r.strategy_labels;
  const h = r.metrics.hybrid;
  const q = r.quality;

  return (
    <>
      <div className={`alert quality-${q.level}`}>
        <div className="quality-head">
          <strong>Оцінка моделі: {q.label}</strong>
          <span className="pill">score {q.score}/7</span>
        </div>
        <ul className="quality-reasons">
          {q.reasons.map((x, i) => <li key={i}>{x}</li>)}
        </ul>
      </div>

      <div className="grid-4" style={{ marginBottom: 16 }}>
        <MetricCard label={`NDCG@${k}`} value={h.ndcg.toFixed(4)} />
        <MetricCard label={`Recall@${k}`} value={h.recall.toFixed(4)} />
        <MetricCard label={`Hit rate@${k}`} value={`${(h.hit_rate * 100).toFixed(1)}%`} />
        <MetricCard label="Recall кандидатів" value={`${(r.candidate_recall * 100).toFixed(1)}%`} />
      </div>

      <div className="card">
        <h2>Порівняння стратегій @{k}</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>стратегія</th>
                {METRICS.map(([m, l]) => <th key={m}>{l}</th>)}
              </tr>
            </thead>
            <tbody>
              {strategies.map((s) => (
                <tr key={s}>
                  <td><b style={{ color: STRAT_COLORS[s] }}>●</b> {labels[s]}</td>
                  {METRICS.map(([m]) => (
                    <td key={m} className="num">
                      {m === "coverage" || m === "hit_rate" ? `${(r.metrics[s][m] * 100).toFixed(1)}%` : r.metrics[s][m].toFixed(4)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Plot
          data={strategies.map((s) => ({
            x: METRICS.slice(0, 5).map(([, l]) => l),
            y: METRICS.slice(0, 5).map(([m]) => r.metrics[s][m]),
            type: "bar",
            name: labels[s],
            marker: { color: STRAT_COLORS[s] },
          }))}
          layout={{ barmode: "group", legend: { orientation: "h", y: -0.2 } }}
          style={{ height: 320 }}
        />
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Recall@K та NDCG@K залежно від K</h2>
          <Plot
            data={strategies.flatMap((s) => [
              {
                x: r.k_curve[s].map((d) => d.k), y: r.k_curve[s].map((d) => d.recall),
                type: "scatter", mode: "lines+markers", name: `${labels[s]} · recall`, line: { color: STRAT_COLORS[s] },
              },
              {
                x: r.k_curve[s].map((d) => d.k), y: r.k_curve[s].map((d) => d.ndcg),
                type: "scatter", mode: "lines", name: `${labels[s]} · ndcg`, line: { color: STRAT_COLORS[s], dash: "dot" },
              },
            ])}
            layout={{ xaxis: { title: "K", type: "log" }, legend: { orientation: "h", y: -0.3, font: { size: 10 } } }}
          />
        </div>
        <div className="card">
          <h2>Важливість ознак LGBMRanker (gain)</h2>
          <Plot
            data={[{
              x: [...r.feature_importance].reverse().map((f) => f.importance),
              y: [...r.feature_importance].reverse().map((f) => f.label),
              type: "bar", orientation: "h", marker: { color: "#8b5cf6" },
            }]}
            layout={{ margin: { l: 250, r: 20, t: 20, b: 40 } }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>NDCG@{k} за сегментами активності</h2>
          <p className="loading-text">Холодні користувачі мають мало історії, тож для них важливіші популярність і жанри.</p>
          <Plot
            data={strategies.map((s) => ({
              x: r.segments.map((g) => `${g.segment} (n=${g.n_users})`),
              y: r.segments.map((g) => g[s]),
              type: "bar", name: labels[s], marker: { color: STRAT_COLORS[s] },
            }))}
            layout={{ barmode: "group", legend: { orientation: "h", y: -0.25 } }}
            style={{ height: 320 }}
          />
        </div>
        <div className="card">
          <h2>Деталі тренування</h2>
          <div className="table-wrap">
            <table>
              <tbody>
                {[
                  ["Train / test оцінок", `${r.info.n_train} / ${r.info.n_test}`],
                  ["Користувачів в оцінці", r.info.n_eval_users],
                  ["Груп (qid) для ранжувальника", r.info.n_ranker_users],
                  ["Рядків (user, candidate) для ранжувальника", r.info.n_ranker_rows],
                  ["Розмірність SVD", r.info.n_components],
                  ["Пояснена дисперсія SVD", `${(r.info.explained_variance * 100).toFixed(1)}%`],
                  ["Індекс", r.info.index_backend],
                  ["Час тренування", `${r.info.train_seconds} с`],
                ].map(([a, b]) => (
                  <tr key={a}><td>{a}</td><td className="num">{b}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </>
  );
}
