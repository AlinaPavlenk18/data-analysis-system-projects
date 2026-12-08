import React, { useEffect, useState } from "react";
import { api } from "../api/client";

export default function PredictionPage({ modelStatus, columns }) {
  const [mode, setMode] = useState("single");

  if (!modelStatus.trained) {
    return (
      <>
        <PageHeader />
        <div className="alert info">
          Модель ще не натренована. Перейдіть на вкладку «Тренування моделі», оберіть ознаки та натисніть Train Model.
        </div>
      </>
    );
  }

  return (
    <>
      <PageHeader />
      <div className="tabs">
        <button className={`tab-btn ${mode === "single" ? "active" : ""}`} onClick={() => setMode("single")}>
          Прогноз для одного об'єкта
        </button>
        <button className={`tab-btn ${mode === "batch" ? "active" : ""}`} onClick={() => setMode("batch")}>
          Пакетний прогноз (CSV)
        </button>
      </div>
      {mode === "single" ? (
        <SinglePrediction modelStatus={modelStatus} columns={columns} />
      ) : (
        <BatchPrediction />
      )}
    </>
  );
}

function SinglePrediction({ modelStatus, columns }) {
  const featureCols = modelStatus.feature_cols || [];
  const numericSet = new Set(modelStatus.numeric_cols || []);
  const categoricalCols = modelStatus.categorical_cols || [];

  const [values, setValues] = useState({});
  const [categoryOptions, setCategoryOptions] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [prediction, setPrediction] = useState(null);

  useEffect(() => {
    Promise.all(categoricalCols.map((c) => api.categories(c).then((r) => [c, r.values])))
      .then((pairs) => setCategoryOptions(Object.fromEntries(pairs)))
      .catch(() => {});
    api.sample(1).then((rows) => {
      if (rows[0]) setValues(rows[0]);
    }).catch(() => {});
  }, [modelStatus]);

  const setVal = (k, v) => setValues((prev) => ({ ...prev, [k]: v }));

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictSingle(values);
      setPrediction(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid-2">
      <div className="card">
        <h2>Параметри об'єкта</h2>
        <div className="two-col-form" style={{ maxHeight: 520, overflowY: "auto", paddingRight: 8 }}>
          {featureCols.map((f) => (
            <div className="field" key={f}>
              <label>{f}</label>
              {numericSet.has(f) ? (
                <input
                  type="number"
                  value={values[f] ?? ""}
                  onChange={(e) => setVal(f, e.target.value === "" ? "" : Number(e.target.value))}
                />
              ) : (
                <select value={values[f] ?? ""} onChange={(e) => setVal(f, e.target.value)}>
                  <option value="">—</option>
                  {(categoryOptions[f] || []).map((opt) => (
                    <option key={opt} value={opt}>{opt}</option>
                  ))}
                </select>
              )}
            </div>
          ))}
        </div>
        <button className="btn" onClick={handlePredict} disabled={loading} style={{ marginTop: 12 }}>
          {loading ? "Обчислення…" : "Отримати прогноз"}
        </button>
      </div>

      <div className="card">
        <h2>Результат</h2>
        {error && <div className="alert error">{error}</div>}
        {prediction != null && !error ? (
          <div className="predict-result">
            <div className="metric-card predict-hero">
              <div className="label">передбачена ціна</div>
              <div className="value" style={{ fontSize: "2.1rem" }}>
                ${Number(prediction.predicted_price).toLocaleString(undefined, { maximumFractionDigits: 0 })}
              </div>
            </div>
            {prediction.price_range && (
              <div className="grid-2" style={{ marginTop: 14 }}>
                <div className="metric-card">
                  <div className="label">діапазон (−5%)</div>
                  <div className="value" style={{ fontSize: "1.25rem" }}>
                    ${Number(prediction.price_range.min).toLocaleString(undefined, { maximumFractionDigits: 0 })}
                  </div>
                </div>
                <div className="metric-card">
                  <div className="label">діапазон (+5%)</div>
                  <div className="value" style={{ fontSize: "1.25rem" }}>
                    ${Number(prediction.price_range.max).toLocaleString(undefined, { maximumFractionDigits: 0 })}
                  </div>
                </div>
              </div>
            )}
            {prediction.confidence != null && (
              <p className="loading-text" style={{ marginTop: 14 }}>
                Орієнтовна впевненість: {(prediction.confidence * 100).toFixed(0)}%
                {" "}(на основі MAPE на тестовій вибірці; цільова точність POC — 5–7%).
              </p>
            )}
          </div>
        ) : (
          <p className="loading-text">Заповніть параметри зліва і натисніть «Отримати прогноз».</p>
        )}
      </div>
    </div>
  );
}

function BatchPrediction() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictBatch(file);
      setResult(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card">
      <h2>Завантажити CSV з об'єктами</h2>
      <p className="loading-text" style={{ marginBottom: 12 }}>
        CSV має містити колонки, що використовувались при тренуванні моделі (колонка price — необов'язкова, якщо є, буде порахована похибка).
      </p>
      <div className="btn-row">
        <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0])} />
        <button className="btn" onClick={handleUpload} disabled={!file || loading}>
          {loading ? "Обробка…" : "Прогнозувати"}
        </button>
      </div>
      {error && <div className="alert error" style={{ marginTop: 14 }}>{error}</div>}

      {result && (
        <>
          <div className="alert success" style={{ marginTop: 16 }}>
            Оброблено {result.n_rows} рядків.
          </div>
          <div className="btn-row" style={{ marginBottom: 12 }}>
            <a className="btn secondary" href={api.batchExportUrl()}>Завантажити результат CSV</a>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>{result.columns.map((c) => <th key={c}>{c}</th>)}</tr>
              </thead>
              <tbody>
                {result.preview.slice(0, 50).map((row, i) => (
                  <tr key={i}>
                    {result.columns.map((c) => <td key={c} className="num">{fmtCell(row[c])}</td>)}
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

function fmtCell(v) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? v : v.toFixed(2);
  return String(v);
}

function PageHeader() {
  return (
    <div className="page-header">
      <p className="eyebrow">03 · прогноз</p>
      <h1>Прогноз ціни</h1>
      <p>Індивідуальний прогноз для одного об'єкта або пакетна обробка CSV-файлу. Зміна цих полів не впливає на тренування моделі.</p>
    </div>
  );
}
