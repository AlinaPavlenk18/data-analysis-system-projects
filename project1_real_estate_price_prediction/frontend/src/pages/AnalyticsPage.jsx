import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";

const CATEGORY_DEFAULTS = ["city", "state", "property_type", "condition"];

export default function AnalyticsPage({ modelStatus, columns }) {
  const [tab, setTab] = useState("aggregation");

  if (!modelStatus.trained) {
    return (
      <>
        <PageHeader />
        <div className="alert info">
          Модель ще не натренована. Перейдіть на вкладку «Тренування моделі» спочатку.
        </div>
      </>
    );
  }

  return (
    <>
      <PageHeader />
      <div className="tabs">
        <button className={`tab-btn ${tab === "aggregation" ? "active" : ""}`} onClick={() => setTab("aggregation")}>Агрегація по категоріях</button>
        <button className={`tab-btn ${tab === "avp" ? "active" : ""}`} onClick={() => setTab("avp")}>Actual vs Predicted</button>
        <button className={`tab-btn ${tab === "sensitivity" ? "active" : ""}`} onClick={() => setTab("sensitivity")}>Аналіз чутливості</button>
      </div>

      {tab === "aggregation" && <Aggregation modelStatus={modelStatus} />}
      {tab === "avp" && <ActualVsPredicted />}
      {tab === "sensitivity" && <Sensitivity modelStatus={modelStatus} columns={columns} />}
    </>
  );
}

function Aggregation({ modelStatus }) {
  const catOptions = Array.from(
    new Set([...CATEGORY_DEFAULTS, ...(modelStatus.categorical_cols || [])])
  ).filter((c) => (modelStatus.categorical_cols || []).includes(c) || CATEGORY_DEFAULTS.includes(c));

  const [groupBy, setGroupBy] = useState(catOptions[0] || "city");
  const [useFull, setUseFull] = useState(true);
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.aggregation({ group_by: groupBy, use_full_dataset: useFull });
      setRows(res.rows);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { run(); }, []); // eslint-disable-line

  return (
    <div className="card">
      <h2>Агрегація актуальних/прогнозованих цін</h2>
      <div className="btn-row" style={{ marginBottom: 16 }}>
        <div className="field" style={{ marginBottom: 0, minWidth: 220 }}>
          <label>Групувати за</label>
          <select value={groupBy} onChange={(e) => setGroupBy(e.target.value)}>
            {catOptions.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="field checkbox-row" style={{ marginBottom: 0, marginTop: 20 }}>
          <input type="checkbox" id="usefull" checked={useFull} onChange={(e) => setUseFull(e.target.checked)} />
          <label htmlFor="usefull" style={{ margin: 0 }}>на всьому датасеті (інакше лише hold-out тест)</label>
        </div>
        <button className="btn" style={{ marginTop: 20 }} onClick={run} disabled={loading}>
          {loading ? "…" : "Оновити"}
        </button>
        <a className="btn secondary" style={{ marginTop: 20 }} href={api.aggregationExportUrl(groupBy, useFull)}>
          Експорт CSV
        </a>
      </div>

      {error && <div className="alert error">{error}</div>}

      {rows.length > 0 && (
        <>
          <Plot
            data={[
              { x: rows.map((r) => r.category), y: rows.map((r) => r.mean_actual_price), type: "bar", name: "факт (сер.)" },
              { x: rows.map((r) => r.category), y: rows.map((r) => r.mean_predicted_price), type: "bar", name: "прогноз (сер.)" },
            ]}
            layout={{ barmode: "group", height: 340, xaxis: { automargin: true } }}
            style={{ height: 340 }}
          />
          <div className="table-wrap" style={{ marginTop: 14 }}>
            <table>
              <thead>
                <tr>
                  <th>категорія</th><th>к-сть</th><th>факт (сер.)</th><th>факт (медіана)</th>
                  <th>прогноз (сер.)</th><th>прогноз (медіана)</th><th>MAE</th><th>MAPE</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.category}>
                    <td>{String(r.category)}</td>
                    <td className="num">{r.record_count}</td>
                    <td className="num">${r.mean_actual_price.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                    <td className="num">${r.median_actual_price.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                    <td className="num">${r.mean_predicted_price.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                    <td className="num">${r.median_predicted_price.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                    <td className="num">${r.mean_abs_error.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                    <td className="num">{r.mean_abs_pct_error.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function ActualVsPredicted() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.actualVsPredicted().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!data) return <p className="loading-text">Завантаження…</p>;

  const vals = data.actual_vs_predicted.map((d) => d.actual);
  const lo = Math.min(...vals), hi = Math.max(...vals);

  return (
    <div className="grid-2">
      <div className="card">
        <h2>Actual vs Predicted (тестова вибірка останнього тренування)</h2>
        <Plot
          data={[
            { x: data.actual_vs_predicted.map((d) => d.actual), y: data.actual_vs_predicted.map((d) => d.predicted), mode: "markers", type: "scattergl", marker: { size: 5, opacity: 0.5, color: "#8b5cf6" } },
            { x: [lo, hi], y: [lo, hi], mode: "lines", type: "scatter", line: { color: "#f472b6", dash: "dash" } },
          ]}
          layout={{ xaxis: { title: "фактична ціна" }, yaxis: { title: "передбачена ціна" } }}
        />
      </div>
      <div className="card">
        <h2>Розподіл залишків</h2>
        <Plot
          data={[{ x: data.residuals.map((d) => d.residual), type: "histogram", marker: { color: "#22d3ee" } }]}
          layout={{ xaxis: { title: "залишок" }, yaxis: { title: "частота" } }}
        />
      </div>
    </div>
  );
}

function Sensitivity({ modelStatus, columns }) {
  const numericCols = modelStatus.numeric_cols || [];
  const categoricalCols = modelStatus.categorical_cols || [];
  const [baseline, setBaseline] = useState(null);
  const [numFeature, setNumFeature] = useState(numericCols[0] || "");
  const [numMin, setNumMin] = useState(0);
  const [numMax, setNumMax] = useState(100);
  const [numResult, setNumResult] = useState(null);

  const [catFeature, setCatFeature] = useState(categoricalCols[0] || "");
  const [catCategories, setCatCategories] = useState([]);
  const [catAll, setCatAll] = useState([]);
  const [catResult, setCatResult] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.sample(1).then((rows) => {
      if (rows[0]) setBaseline(rows[0]);
    });
  }, []);

  useEffect(() => {
    if (baseline && numFeature) {
      const v = Number(baseline[numFeature]) || 100;
      setNumMin(Math.max(0, v * 0.3));
      setNumMax(v * 2.5);
    }
  }, [numFeature, baseline]);

  useEffect(() => {
    if (catFeature) {
      api.categories(catFeature).then((r) => {
        setCatAll(r.values);
        setCatCategories(r.values.slice(0, 6));
      });
    }
  }, [catFeature]);

  const runNumeric = async () => {
    setError(null);
    try {
      const res = await api.sensitivityNumeric({
        baseline, target_feature: numFeature, value_min: Number(numMin), value_max: Number(numMax), steps: 25,
      });
      setNumResult(res);
    } catch (e) { setError(e.message); }
  };

  const runCategorical = async () => {
    setError(null);
    try {
      const res = await api.sensitivityCategorical({
        baseline, target_feature: catFeature, categories: catCategories,
      });
      setCatResult(res);
    } catch (e) { setError(e.message); }
  };

  if (!baseline) return <p className="loading-text">Завантаження базового об'єкта…</p>;

  return (
    <>
      {error && <div className="alert error">{error}</div>}
      <div className="grid-2">
        <div className="card">
          <h2>Числова чутливість</h2>
          <p className="loading-text" style={{ marginBottom: 10 }}>
            Змінюємо одну числову ознаку, решта характеристик фіксовані (базовий випадковий об'єкт з датасету).
          </p>
          <div className="field">
            <label>Ознака</label>
            <select value={numFeature} onChange={(e) => setNumFeature(e.target.value)}>
              {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
          <div className="two-col-form">
            <div className="field"><label>мін.</label><input type="number" value={numMin} onChange={(e) => setNumMin(e.target.value)} /></div>
            <div className="field"><label>макс.</label><input type="number" value={numMax} onChange={(e) => setNumMax(e.target.value)} /></div>
          </div>
          <button className="btn" onClick={runNumeric}>Запустити аналіз</button>
          {numResult && (
            <Plot
              style={{ marginTop: 16, height: 300 }}
              layout={{ height: 300, xaxis: { title: numFeature }, yaxis: { title: "передбачена ціна" } }}
              data={[{ x: numResult.points.map((p) => p.value), y: numResult.points.map((p) => p.predicted_price), mode: "lines+markers", type: "scatter", line: { color: "#8b5cf6" } }]}
            />
          )}
        </div>

        <div className="card">
          <h2>Категоріальна чутливість</h2>
          <p className="loading-text" style={{ marginBottom: 10 }}>
            Змінюємо одну категоріальну ознаку між значеннями, решта фіксована.
          </p>
          <div className="field">
            <label>Ознака</label>
            <select value={catFeature} onChange={(e) => setCatFeature(e.target.value)}>
              {categoricalCols.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
          <div className="field">
            <label>Категорії (мультивибір)</label>
            <select multiple value={catCategories} onChange={(e) => setCatCategories(Array.from(e.target.selectedOptions, (o) => o.value))} style={{ height: 120 }}>
              {catAll.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
          <button className="btn" onClick={runCategorical} disabled={catCategories.length === 0}>Запустити аналіз</button>
          {catResult && (
            <Plot
              style={{ marginTop: 16, height: 300 }}
              layout={{ height: 300, xaxis: { title: catFeature }, yaxis: { title: "передбачена ціна" } }}
              data={[{ x: catResult.points.map((p) => p.category), y: catResult.points.map((p) => p.predicted_price), type: "bar" }]}
            />
          )}
        </div>
      </div>
    </>
  );
}

function PageHeader() {
  return (
    <div className="page-header">
      <p className="eyebrow">04 · аналітика</p>
      <h1>Аналітика та чутливість</h1>
      <p>Агрегація фактичних/прогнозованих цін по категоріях, огляд якості моделі та аналіз чутливості до окремих ознак.</p>
    </div>
  );
}
