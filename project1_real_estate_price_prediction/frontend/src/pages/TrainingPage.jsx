import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";
import MetricCard from "../components/MetricCard.jsx";

const MODEL_TYPES = [
  { id: "random_forest", label: "Random Forest" },
  { id: "xgboost", label: "XGBoost" },
  { id: "lightgbm", label: "LightGBM" },
];

/** Core drivers of synthetic price (+ useful proxies). Drops noise & redundant flags. */
const RECOMMENDED_FEATURES = [
  "city",
  "living_area_sqft",
  "lot_size_sqft",
  "distance_to_city_center_miles",
  "median_household_income",
  "mortgage_rate_pct",
  "bedrooms",
  "bathrooms",
  "property_age_years",
  "years_since_renovation",
  "garage_spaces",
  "property_type",
  "condition",
  "kitchen_quality",
  "has_pool",
  "has_basement",
  "has_garden",
  "has_fireplace",
  "has_view",
  "solar_panels",
  "neighborhood_quality_score",
  "school_quality_score",
  "safety_score",
];

function recommendedSet(allFeatures) {
  const available = new Set(allFeatures || []);
  const picked = RECOMMENDED_FEATURES.filter((f) => available.has(f));
  // If dataset is not the synthetic one, fall back to all features
  return new Set(picked.length >= 8 ? picked : allFeatures);
}

export default function TrainingPage({ columns, datasetReady, onTrained }) {
  const [selected, setSelected] = useState(new Set());
  const [modelType, setModelType] = useState("lightgbm");
  const [testSize, setTestSize] = useState(0.2);
  const [cvFolds, setCvFolds] = useState(5);
  const [useCv, setUseCv] = useState(true);
  const [outlierStrategy, setOutlierStrategy] = useState("none");
  const [iqrMult, setIqrMult] = useState(1.5);
  const [params, setParams] = useState(defaultParams("lightgbm"));
  const [training, setTraining] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (columns) setSelected(recommendedSet(columns.all_features));
  }, [columns]);

  useEffect(() => {
    setParams(defaultParams(modelType));
  }, [modelType]);

  const toggleFeature = (f) => {
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(f) ? next.delete(f) : next.add(f);
      return next;
    });
  };

  const selectAll = (list) =>
    setSelected((prev) => new Set([...prev, ...list]));
  const clearAll = (list) =>
    setSelected((prev) => new Set([...prev].filter((x) => !list.includes(x))));
  const applyRecommended = () => {
    if (columns) setSelected(recommendedSet(columns.all_features));
  };

  const handleTrain = async () => {
    setTraining(true);
    setError(null);
    try {
      const payload = {
        feature_cols: [...selected],
        model_type: modelType,
        model_params: params,
        test_size: Number(testSize),
        cv_folds: useCv ? Number(cvFolds) : null,
        outlier_strategy: outlierStrategy,
        iqr_multiplier: Number(iqrMult),
      };
      const res = await api.train(payload);
      setResult(res);
      onTrained();
    } catch (e) {
      setError(e.message);
    } finally {
      setTraining(false);
    }
  };

  if (!datasetReady) {
    return (
      <>
        <PageHeader />
        <div className="alert info">
          Датасет ще не завантажено. Перейдіть на вкладку EDA і згенеруйте дані спочатку.
        </div>
      </>
    );
  }

  if (!columns) return <p className="loading-text">Завантаження колонок…</p>;

  return (
    <>
      <PageHeader />

      <div className="card">
        <h2>1 · Ознаки для тренування</h2>
        <p className="loading-text" style={{ marginBottom: 12 }}>
          За замовчуванням обрано <strong>рекомендований набір (~23)</strong>:
          ознаки, що реально впливають на ціну. Шум і дублікати вимкнені.
          Вибір тут впливає лише на тренування — не на прогноз чи аналітику.
        </p>
        <div className="btn-row" style={{ marginBottom: 14 }}>
          <button type="button" className="btn secondary" onClick={applyRecommended}>
            Рекомендовані
          </button>
          <button
            type="button"
            className="btn secondary"
            onClick={() => setSelected(new Set(columns.all_features))}
          >
            Усі ознаки
          </button>
        </div>

        <FeatureGroup
          title="Числові"
          list={columns.numeric}
          selected={selected}
          toggle={toggleFeature}
          selectAll={selectAll}
          clearAll={clearAll}
        />
        <div style={{ height: 14 }} />
        <FeatureGroup
          title="Категоріальні"
          list={columns.categorical}
          selected={selected}
          toggle={toggleFeature}
          selectAll={selectAll}
          clearAll={clearAll}
        />
        <p className="loading-text" style={{ marginTop: 10 }}>
          Обрано {selected.size} з {columns.all_features.length} ознак.
        </p>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>2 · Модель</h2>
          <div className="field">
            <label>Алгоритм</label>
            <select value={modelType} onChange={(e) => setModelType(e.target.value)}>
              {MODEL_TYPES.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
          </div>
          <ParamFields modelType={modelType} params={params} setParams={setParams} />
        </div>

        <div className="card">
          <h2>3 · Валідація</h2>
          <div className="field">
            <label>Розмір тестової вибірки: {(testSize * 100).toFixed(0)}%</label>
            <input
              type="range"
              min="0.1"
              max="0.4"
              step="0.05"
              value={testSize}
              onChange={(e) => setTestSize(e.target.value)}
            />
          </div>
          <div className="field checkbox-row">
            <input
              type="checkbox"
              id="usecv"
              checked={useCv}
              onChange={(e) => setUseCv(e.target.checked)}
            />
            <label htmlFor="usecv" style={{ margin: 0 }}>Також K-fold крос-валідація</label>
          </div>
          {useCv && (
            <div className="field" style={{ maxWidth: 160 }}>
              <label>К-сть блоків (K)</label>
              <input type="number" min="2" max="10" value={cvFolds} onChange={(e) => setCvFolds(e.target.value)} />
            </div>
          )}

          <div className="two-col-form" style={{ marginTop: 6 }}>
            <div className="field">
              <label>Обробка викидів (IQR, лише train-частина)</label>
              <select value={outlierStrategy} onChange={(e) => setOutlierStrategy(e.target.value)}>
                <option value="none">Не обробляти</option>
                <option value="clip">Обрізати ознаки до меж IQR (winsorize)</option>
                <option value="remove">Видалити рядки з викидами ціни</option>
                <option value="both">Обрізати ознаки + видалити викиди ціни</option>
              </select>
            </div>
            {outlierStrategy !== "none" && (
              <div className="field">
                <label>Множник IQR (k): {Number(iqrMult).toFixed(1)}</label>
                <input type="range" min="1" max="3" step="0.5" value={iqrMult} onChange={(e) => setIqrMult(e.target.value)} />
              </div>
            )}
          </div>

          <div className="btn-row" style={{ marginTop: 18 }}>
            <button className="btn" onClick={handleTrain} disabled={training || selected.size === 0}>
              {training ? "Тренування…" : "Train Model"}
            </button>
          </div>
          {error && <div className="alert error" style={{ marginTop: 14 }}>{error}</div>}
        </div>
      </div>

      {result && <Results result={result} />}
    </>
  );
}

function FeatureGroup({ title, list, selected, toggle, selectAll, clearAll }) {
  return (
    <div>
      <div className="btn-row" style={{ marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>{title} ({list.length})</h3>
        <button className="btn secondary" style={{ padding: "4px 10px", fontSize: "0.75rem" }} onClick={() => selectAll(list)}>обрати всі</button>
        <button className="btn secondary" style={{ padding: "4px 10px", fontSize: "0.75rem" }} onClick={() => clearAll(list)}>очистити</button>
      </div>
      <div className="checkbox-grid">
        {list.map((f) => (
          <label className="checkbox-row" key={f}>
            <input type="checkbox" checked={selected.has(f)} onChange={() => toggle(f)} />
            {f}
          </label>
        ))}
      </div>
    </div>
  );
}

function defaultParams(modelType) {
  if (modelType === "random_forest") {
    return { n_estimators: 200, max_depth: 14, min_samples_split: 2, min_samples_leaf: 1, max_features: "sqrt" };
  }
  if (modelType === "xgboost") {
    return { n_estimators: 800, max_depth: 6, learning_rate: 0.05, subsample: 0.8, colsample_bytree: 0.8 };
  }
  return { n_estimators: 800, max_depth: -1, learning_rate: 0.05, num_leaves: 48, subsample: 0.8, colsample_bytree: 0.8 };
}

function ParamFields({ modelType, params, setParams }) {
  const upd = (k, v) => setParams((p) => ({ ...p, [k]: v }));

  if (modelType === "random_forest") {
    return (
      <div className="two-col-form">
        <NumField label="n_estimators" v={params.n_estimators} set={(v) => upd("n_estimators", v)} />
        <NumField label="max_depth" v={params.max_depth} set={(v) => upd("max_depth", v)} />
        <NumField label="min_samples_split" v={params.min_samples_split} set={(v) => upd("min_samples_split", v)} />
        <NumField label="min_samples_leaf" v={params.min_samples_leaf} set={(v) => upd("min_samples_leaf", v)} />
        <div className="field">
          <label>max_features</label>
          <select value={params.max_features} onChange={(e) => upd("max_features", e.target.value)}>
            <option value="sqrt">sqrt</option>
            <option value="log2">log2</option>
            <option value="1.0">всі (1.0)</option>
          </select>
        </div>
      </div>
    );
  }

  if (modelType === "xgboost") {
    return (
      <div className="two-col-form">
        <NumField label="n_estimators" v={params.n_estimators} set={(v) => upd("n_estimators", v)} />
        <NumField label="max_depth" v={params.max_depth} set={(v) => upd("max_depth", v)} />
        <NumField label="learning_rate" v={params.learning_rate} step="0.01" set={(v) => upd("learning_rate", v)} />
        <NumField label="subsample" v={params.subsample} step="0.05" set={(v) => upd("subsample", v)} />
        <NumField label="colsample_bytree" v={params.colsample_bytree} step="0.05" set={(v) => upd("colsample_bytree", v)} />
      </div>
    );
  }

  return (
    <div className="two-col-form">
      <NumField label="n_estimators" v={params.n_estimators} set={(v) => upd("n_estimators", v)} />
      <NumField label="num_leaves" v={params.num_leaves} set={(v) => upd("num_leaves", v)} />
      <NumField label="learning_rate" v={params.learning_rate} step="0.01" set={(v) => upd("learning_rate", v)} />
      <NumField label="subsample" v={params.subsample} step="0.05" set={(v) => upd("subsample", v)} />
      <NumField label="colsample_bytree" v={params.colsample_bytree} step="0.05" set={(v) => upd("colsample_bytree", v)} />
    </div>
  );
}

function NumField({ label, v, set, step = "1" }) {
  return (
    <div className="field">
      <label>{label}</label>
      <input type="number" step={step} value={v} onChange={(e) => set(Number(e.target.value))} />
    </div>
  );
}

function Results({ result }) {
  const m = result.metrics;
  const q = result.quality;
  const ed = result.error_distribution;
  const cv = result.cv_metrics;
  const money = (v) => `$${Number(v).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;

  const oh = result.outlier_handling;
  const ohLabel = { none: "без обробки", clip: "обрізання ознак", remove: "видалення викидів ціни", both: "обрізання + видалення" };

  return (
    <>
      {oh && oh.strategy !== "none" && (
        <div className="alert info">
          Викиди: <b>{ohLabel[oh.strategy]}</b> (k = {oh.iqr_multiplier})
          {oh.train_rows_removed > 0 && <> · видалено {oh.train_rows_removed} рядків з train</>}
          . Тестова вибірка не змінювалась.
        </div>
      )}

      <div className="card">
        <h2>Метрики регресії (hold-out · {(result.test_size * 100).toFixed(0)}% тест · {result.n_test} записів)</h2>
        <div className="grid-4">
          <MetricCard label="MAE" value={money(m.mae)} />
          <MetricCard label="RMSE" value={money(m.rmse)} />
          <MetricCard label="R²" value={m.r2.toFixed(3)} />
          <MetricCard label="MAPE" value={`${m.mape.toFixed(2)}%`} />
        </div>
        <div className="grid-4" style={{ marginTop: 12 }}>
          <MetricCard label="Median AE" value={money(m.median_ae)} />
          <MetricCard label="Explained var" value={(m.explained_variance ?? 0).toFixed(3)} />
          <MetricCard label="MSE (loss)" value={money(m.mse)} />
          <MetricCard label="Max error" value={money(m.max_error)} />
        </div>
        <div className="grid-4" style={{ marginTop: 12 }}>
          <MetricCard label="±5% «accuracy»" value={`${(m.within_5pct ?? 0).toFixed(1)}%`} />
          <MetricCard label="±7% «accuracy»" value={`${(m.within_7pct ?? 0).toFixed(1)}%`} />
          <MetricCard label="±10% «accuracy»" value={`${(m.within_10pct ?? 0).toFixed(1)}%`} />
          <MetricCard label="bias (mean residual)" value={money(m.mean_residual ?? 0)} />
        </div>
        <p className="loading-text" style={{ marginTop: 14 }}>
          Час тренування: {result.train_seconds.toFixed(2)}с · {result.n_train} train / {result.n_test} test ·
          σ залишків: {money(m.std_residual ?? 0)}
        </p>
      </div>
      {q && (
        <div className={`alert quality-${q.level}`} style={{ marginBottom: 18 }}>
          <div className="quality-head">
            <strong>Оцінка навчання: {q.label}</strong>
            <span className="pill">score {q.score}/9</span>
          </div>
          <p style={{ margin: "8px 0 0" }}>{q.summary}</p>
          <ul className="quality-reasons">
            {(q.reasons || []).map((r, i) => <li key={i}>{r}</li>)}
          </ul>
          <p className="loading-text" style={{ marginTop: 10, marginBottom: 0 }}>{q.note}</p>
        </div>
      )}

      {cv && (
        <div className="card">
          <h2>K-fold крос-валідація (K={cv.folds})</h2>
          <div className="grid-4">
            <MetricCard label="MAE (сер. ±σ)" value={`${money(cv.mae_mean)} ± ${money(cv.mae_std)}`} />
            <MetricCard label="RMSE (сер.)" value={money(cv.rmse_mean ?? 0)} />
            <MetricCard label="R² (сер. ±σ)" value={`${cv.r2_mean.toFixed(3)} ± ${cv.r2_std.toFixed(3)}`} />
            <MetricCard label="MAPE (сер.)" value={`${(cv.mape_mean ?? 0).toFixed(2)}%`} />
          </div>
          <div className="grid-2" style={{ marginTop: 16 }}>
            <Plot
              data={[
                {
                  x: cv.mae_per_fold.map((_, i) => `Fold ${i + 1}`),
                  y: cv.mae_per_fold,
                  type: "bar",
                  name: "MAE",
                  marker: { color: "#8b5cf6" },
                },
                cv.rmse_per_fold && {
                  x: cv.rmse_per_fold.map((_, i) => `Fold ${i + 1}`),
                  y: cv.rmse_per_fold,
                  type: "bar",
                  name: "RMSE",
                  marker: { color: "#22d3ee" },
                },
              ].filter(Boolean)}
              layout={{ barmode: "group", height: 300, yaxis: { title: "$" }, title: "MAE / RMSE по фолдах" }}
              style={{ height: 300 }}
            />
            <Plot
              data={[
                {
                  x: cv.r2_per_fold.map((_, i) => `Fold ${i + 1}`),
                  y: cv.r2_per_fold,
                  type: "scatter",
                  mode: "lines+markers",
                  name: "R²",
                  line: { color: "#8b5cf6" },
                },
                cv.mape_per_fold && {
                  x: cv.mape_per_fold.map((_, i) => `Fold ${i + 1}`),
                  y: cv.mape_per_fold,
                  type: "scatter",
                  mode: "lines+markers",
                  name: "MAPE %",
                  yaxis: "y2",
                  line: { color: "#f472b6" },
                },
              ].filter(Boolean)}
              layout={{
                height: 300,
                yaxis: { title: "R²" },
                yaxis2: { title: "MAPE %", overlaying: "y", side: "right" },
                title: "R² і MAPE по фолдах",
                legend: { orientation: "h" },
              }}
              style={{ height: 300 }}
            />
          </div>
        </div>
      )}

      <div className="grid-2">
        <div className="card">
          <h2>Actual vs Predicted</h2>
          <Plot
            data={[
              {
                x: result.actual_vs_predicted.map((d) => d.actual),
                y: result.actual_vs_predicted.map((d) => d.predicted),
                mode: "markers",
                type: "scattergl",
                marker: { size: 5, opacity: 0.5, color: "#8b5cf6" },
                name: "об'єкти",
              },
              (() => {
                const vals = result.actual_vs_predicted.map((d) => d.actual);
                const lo = Math.min(...vals), hi = Math.max(...vals);
                return { x: [lo, hi], y: [lo, hi], mode: "lines", type: "scatter", line: { color: "#f472b6", dash: "dash" }, name: "ідеал" };
              })(),
            ]}
            layout={{ xaxis: { title: "фактична ціна" }, yaxis: { title: "передбачена ціна" } }}
          />
        </div>

        <div className="card">
          <h2>Залишки vs predicted</h2>
          <Plot
            data={[{
              x: result.residuals.map((d) => d.predicted),
              y: result.residuals.map((d) => d.residual),
              mode: "markers",
              type: "scattergl",
              marker: { size: 5, opacity: 0.5, color: "#22d3ee" },
            }]}
            layout={{ xaxis: { title: "передбачена ціна" }, yaxis: { title: "залишок (actual − predicted)" } }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Розподіл залишків</h2>
          <Plot
            data={[{
              x: (ed?.residual_sample) || result.residuals.map((d) => d.residual),
              type: "histogram",
              nbinsx: 40,
              marker: { color: "#a78bfa" },
            }]}
            layout={{ xaxis: { title: "залишок $" }, yaxis: { title: "к-сть" }, height: 320 }}
            style={{ height: 320 }}
          />
        </div>

        <div className="card">
          <h2>Розподіл абсолютної % помилки (APE)</h2>
          {ed?.ape_bins ? (
            <Plot
              data={[{
                x: ed.ape_bins,
                y: ed.ape_counts,
                type: "bar",
                marker: { color: "#8b5cf6" },
              }]}
              layout={{ xaxis: { title: "діапазон APE" }, yaxis: { title: "к-сть об'єктів" }, height: 320 }}
              style={{ height: 320 }}
            />
          ) : (
            <p className="loading-text">Немає даних розподілу помилок.</p>
          )}
        </div>
      </div>

      <div className="card">
        <h2>Важливість ознак (top 20)</h2>
        <Plot
          data={[{
            x: result.feature_importance.slice(0, 20).map((f) => f.importance).reverse(),
            y: result.feature_importance.slice(0, 20).map((f) => f.feature).reverse(),
            type: "bar",
            orientation: "h",
            marker: { color: "#22d3ee" },
          }]}
          layout={{ height: 480, margin: { l: 200, r: 24, t: 20, b: 40 } }}
          style={{ height: 480 }}
        />
      </div>
    </>
  );
}

function PageHeader() {
  return (
    <div className="page-header">
      <p className="eyebrow">02 · тренування</p>
      <h1>Тренування моделі</h1>
      <p>
        Оберіть ознаки, алгоритм і параметри валідації, потім натисніть «Train Model».
        Модель тренується лише за явним натисканням кнопки.
      </p>
    </div>
  );
}
